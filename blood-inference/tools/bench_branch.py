#!/usr/bin/env python3
"""Interleave linear and two-path DFlash-2. Require identical greedy token IDs.

The numerator excludes the token produced by prefill. A diversion counts
only if the target explicitly picked the second proposal at the exact fork.
The raw log omits prompt text and token IDs; compare_decode retains IDs for
independent parity debugging. Speed numbers include rejected branches.
"""
import argparse
import collections
import json
import re
from pathlib import Path

from measure_blood import BASE, ROOT, PROMPTS, one, rotate, sha256_file


def parse_mode(value):
    if not re.fullmatch(r"[0-8]:[0-9]{1,5}",value):
        raise ValueError("use <alternate rows>:<margin in thousandths>")
    b,g=map(int,value.split(":"))
    if g>64000 or (not b and g):
        raise ValueError("use 0:0 for linear and 1..8:0..64000 for forked")
    return b,g


def schedule(modes,cases,repeats):
    for rep in range(repeats):
        for j,case in enumerate(rotate(cases,rep)):
            order=rotate(modes,j+rep//2)
            for mode in order[::1 if rep%2==0 else -1]:
                yield rep,case,mode


def summarize_rounds(record,rows):
    split=taken=bonus=0
    extra=0
    if len(record["rounds"])!=record["stats"]["rounds"]:
        raise ValueError("trace is incomplete")
    for step in record["rounds"]:
        n=step["width"]
        main=step["primary"]
        k=step["fork"]
        side=step["diverted"]
        ok=step["accepted"]+1
        if (not 1<=ok<=n<=16 or not 0<=k<main<=n or side not in (0,1)
                or (k==0)!=(main==n)
                or (k and (n!=16 or n-main!=rows))
                or (side and (not k or not k<ok<=k+n-main))
                or (not side and ok>main)):
            raise ValueError(f"impossible speculation counters at round {step['round']}")
        split+=int(k!=0)
        taken+=side
        bonus+=side*(ok-k)
        extra+=n-main
    return dict(forks=split,taken=taken,extra_matches=bonus,alternate_rows=extra)


def candidate_diagnostics(rounds):
    """Describe the main path up to its first rejection for each round.

    A rank of 2 or 3 refers to the predecessor-conditioned shortlist.
    A bucket of 4 includes any other ID. Positions evaluated on a rejected
    suffix are never treated as failed draft predictions. Primary paths
    truncated by the row budget are right-censored in the same way.
    """
    bins = [0,500,1250,2000,3000,4500,8000,16000,64001,65536]
    counts = [dict(from_milli=start,to_milli=stop,verified=0,accepted=0,second=0,third=0,other=0)
              for start,stop in zip(bins,bins[1:])]
    splits = failures = head_hits = third = recovered = trials = 0
    for step in rounds:
        if not step.get("gaps"):
            continue
        main = step["primary"]
        kept = step["primary_count"]
        rank = step["first_miss_rank"]
        if (len(step["gaps"]) != main-1 or not 1 <= kept <= main or rank not in (0,2,3,4)
                or (kept==main) != (rank==0)):
            raise ValueError("Invalid main path calibration sample")
        trials += 1
        splits += int(bool(step["fork"]))
        failures += int(kept < main)
        head_hits += int(rank == 2)
        third += int(rank == 3)
        recovered += int(step["diverted"])
        for pos, gap in enumerate(step["gaps"], start=1):
            if pos > kept:
                break
            if type(gap) is not int or (not 0 <= gap <= 64000 and gap != 65535):
                raise ValueError("Invalid score margin")
            cat = next(b for b in counts if b["from_milli"] <= gap < b["to_milli"])
            cat["verified"] += 1
            if pos < kept:
                cat["accepted"] += 1
            else:
                cat[{2:"second",3:"third",4:"other"}[rank]] += 1
    return dict(rounds=trials,forks=splits,rejections=failures,second=head_hits,
                third=third,other=failures-head_hits-third,recovered=recovered,
                margins=counts)

def execute(args):
    options=["--kernel",str(args.kernel)] if args.kernel else []
    shader=args.kernel or ROOT/"blood-model/kernels/glimmer.metal"
    signatures=dict(cli=sha256_file(args.exe),shader=sha256_file(shader),
                    manifest=sha256_file(args.root/args.target/"blood.json"),
                    assistant=sha256_file(args.root/args.draft/"blood.json"))
    args.trace=True
    records=[]
    baseline={}
    modes=[(0,0)]+[parse_mode(s) for s in args.mode]
    if args.adaptive:
        modes.extend(((-1,0),(-1,args.auto_margin)))
    if len(set(modes))!=len(modes) or len(set(args.cases))!=len(args.cases):
        raise ValueError("Duplicate mode or case")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as f:
        for rep,case,(rows,margin) in schedule(modes,args.cases,args.repeats):
            if rows < 0:
                args.options=options+(["--adaptive-branch","--branch-margin",str(margin)] if margin else [])
                row=one(args,case,1)
                # The adaptive graph can use a linear or forked tile per round.
                widths={x["width"]-x["primary"] for x in row["rounds"] if x["fork"]}
                if len(widths)>1 or (not margin and widths):
                    raise ValueError("unexpected adaptive branch size")
                metric=summarize_rounds(row,next(iter(widths),0))
            else:
                args.options=options+(
                    ["--branch-rows",str(rows),"--branch-margin",str(margin)] if rows else [])
                row=one(args,case,16)
                metric=summarize_rounds(row,rows)
            ref=baseline.setdefault(case,row["id_hash"])
            if ref!=row["id_hash"]:
                raise ValueError(f"ID mismatch in {case} with {rows}:{margin}; comparison stopped")
            if any(t.get("gaps") for t in row["rounds"]):
                row["calibration"] = candidate_diagnostics(row["rounds"])
            row.update(metric,repeat=rep,branch_rows=rows,branch_margin=margin,build=signatures)
            del row["token_ids"]
            del row["options"]
            del row["header"]
            records.append(row)
            print(json.dumps(row,separators=(",",":")),file=f,flush=True)
            print(case,rep,f"{rows}:{margin}",round(row["decode_tps"],2),
                  metric["taken"],metric["forks"],metric["extra_matches"],row["id_hash"][:10],flush=True)
    stats=collections.defaultdict(list)
    for row in records:
        stats[row["branch_rows"],row["branch_margin"]].append(row)
    print("Rows:gap     tok/s     vs linear    emitted/round    alternate hits/forks    extra matches")
    for key in modes:
        group=stats[key]
        total=lambda k:sum(t[k] for t in group)
        gpu=lambda k:sum(t["stats"][k] for t in group)
        rate=(total("tokens")-len(group))*1e9/gpu("decode_ns")
        if key==(0,0):reference=rate
        print("%d:%-6d   %6.2f     %6.3fx     %6.2f         %6d/%-6d        %d" %
             (*key,rate,rate/reference,1+gpu("accepted")/max(1,gpu("rounds")),total("taken"),
              total("forks"),total("extra_matches")))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe",type=Path,default=ROOT/"blood-inference/blood-inference")
    parser.add_argument("--kernel",type=Path)
    parser.add_argument("--target",default="m5-balanced")
    parser.add_argument("--draft",default="m5-dflash-qat")
    parser.add_argument("--root",type=Path,default=BASE/"models")
    parser.add_argument("--tokens",type=int,default=384)
    parser.add_argument("--cases",nargs="+",choices=list(PROMPTS),default=list(PROMPTS)[:4])
    parser.add_argument("--date",default="2026-12-27")
    parser.add_argument("--timeout",type=int,default=1200)
    parser.add_argument("--repeats",type=int,default=2)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--adaptive",action="store_true",help="also time Auto (-1:0) and adaptive two-path Auto")
    parser.add_argument("--auto-margin",type=int,default=2500)
    parser.add_argument("--mode",nargs="+",default=["6:1000","4:2000","7:500"])
    args=parser.parse_args()
    if not 1 <= args.auto_margin <= 64000:parser.error("auto margin should be 1..64000")
    if args.repeats<1 or args.tokens<17 or args.timeout<1:parser.error("use at least 17 decode tokens, a positive timeout and repetition count")
    execute(args)


if __name__=="__main__":
    main()
