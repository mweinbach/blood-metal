#!/usr/bin/env python3
"""Measure cold-prefix prefill, first-token latency and tile-size sensitivity.

Use the release Blood CLI and its real tokenizer. The first request in each
process is reported separately. Timed repetitions reuse weights and execution
graphs but never reuse KV or tokenizer prefixes. Keep prompt text out of logs.
"""
import argparse
import hashlib
import json
from datetime import date
from pathlib import Path
import statistics
import subprocess
import tempfile
import os
import selectors
import sys
import time

from compare_decode import boundary_fixtures, fixtures, prompt_source
from measure_blood import ROOT, BASE, sha256_file


def verify_tiles(parts,n,step,elapsed_ns):
    """Check row coverage, the terminal graph marker and independent timing.

    A terminal tail can be shorter than the rest. Reused rows are disallowed
    by sample(), so the first position is always zero for these traces.
    """
    if (not isinstance(parts,list) or not parts or type(step)!=int or not 1<=step<=1024 or
            type(n)!=int or n<1 or len(parts)!=(n+step-1)//step):
        raise ValueError("Incomplete prefill trace or invalid tile width")
    total=0
    for j,q in enumerate(parts):
        start=j*step
        end=min(start+step,n)
        if (not isinstance(q,dict) or any(type(q.get(k))!=int or q[k]<0 for k in
            ("start","end","gpu_ns","elapsed_ns","hits","builds")) or
            q["start"]!=start or q["end"]!=end or q["gpu_ns"]<=0 or q["elapsed_ns"]<=0 or
            q.get("terminal") is not (end==n)):
            raise ValueError(f"Invalid prefill tile record at index {j}")
        total+=q["gpu_ns"]
    if total!=elapsed_ns:
        raise ValueError("Per-tile durations disagree with the GPU prefill counter")
    return parts


def sample(record, expected):
    s = record["stats"]
    n = s["prompt"]
    if not n or (expected is not None and expected != n) or s["reused"] or s["tokenizer_hits"]:
        raise ValueError("Unexpected prompt length or prefix cache hit")
    if not record["ids"] or len(record["ids"]) != s["tokens"]:
        raise ValueError("Missing greedy IDs")
    gpu, first = s["gpu_prefill_ns"], s["first_ns"]
    if min(gpu, first) <= 0 or s["encoded_ns"] < 0 or s["encoded_ns"] > first:
        raise ValueError("Invalid prefill timing")
    if s.get("prefilled",n)!=n:
        raise ValueError("Unexpected number of evaluated rows")
    start,end=s.get("thermal_start",0),s.get("thermal_end",0)
    if (start not in range(5) or end not in range(5) or s.get("recommended_bytes",0)<0 or
            not isinstance(s.get("low_power",False),bool)):
        raise ValueError("Invalid benchmark conditions")
    trace=record.get("ingest")
    detail={"ingest":verify_tiles(trace,n,record.get("tile"),gpu)} if trace else {}
    return dict(**detail,prompt=n, gpu_ms=gpu/1e6, first_ms=first/1e6, encode_ms=s["encoded_ns"]/1e6,
                gpu_tps=n*1e9/gpu, wall_tps=n*1e9/first, peak_gb=s["peak_device_bytes"]/1e9,
                thermal_start=start, thermal_end=end, low_power=s.get("low_power",False),
                recommended_gb=s.get("recommended_bytes",0)/1e9,
                plans=s["plan_builds"], graph_hits=s["plan_hits"],
                ids=record["ids"])


def result(runs):
    if len(runs) < 2 or len({s["prompt"] for s in runs}) != 1:
        raise ValueError("Need setup and at least one measured pass of the same size")
    if any(s["ids"] != runs[0]["ids"] for s in runs[1:]):
        raise ValueError("Greedy results changed between repeats")
    warm=runs[1:]
    row={k:statistics.median(s[k] for s in warm)
         for k in ("first_ms","gpu_ms","encode_ms","peak_gb")}
    n=runs[0]["prompt"]
    row.update(prompt=n, warm_samples=len(warm), cold_first_ms=runs[0]["first_ms"],
               gpu_tps=n*1000/row["gpu_ms"], wall_tps=n*1000/row["first_ms"],
               gpu_min_ms=min(s["gpu_ms"] for s in warm),gpu_max_ms=max(s["gpu_ms"] for s in warm),
               ids=runs[0]["ids"], graph_builds=sum(s["plans"] for s in warm))
    return row


def resident_records(command, *, timeout, notify=None, cwd=ROOT):
    """Report complete requests, retaining the whole batch for ID validation.

    Read with a deadline even if a child emits a partial line. Do not print
    prompts or completion text. Interrupting the parent also stops inference.
    """
    if timeout<=0:
        raise ValueError("Timeout must be positive")
    rows=[]
    with tempfile.TemporaryFile() as err:
        proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=err,cwd=cwd)
        deadline=time.monotonic()+timeout
        pending=bytearray()
        try:
            with selectors.DefaultSelector() as readable:
                readable.register(proc.stdout,selectors.EVENT_READ)
                while True:
                    left=deadline-time.monotonic()
                    if left<=0 or not readable.select(left):
                        raise subprocess.TimeoutExpired([command[0]],timeout)
                    chunk=os.read(proc.stdout.fileno(),65536)
                    if not chunk:break
                    pending.extend(chunk)
                    while b"\n" in pending:
                        line,_,pending=pending.partition(b"\n")
                        if not line.strip():continue
                        try:
                            row=json.loads(line)
                        except (ValueError,UnicodeError):
                            raise ValueError("Expected a JSON record after each request") from None
                        if not isinstance(row,dict):
                            raise ValueError("Expected a native timing object")
                        rows.append(row)
                        if notify:notify(len(rows),row)
            status=proc.wait(timeout=max(0.01,deadline-time.monotonic()))
            if status:
                err.seek(max(0,err.tell()-400))
                hint=err.read().decode("utf-8","replace").strip()
                raise RuntimeError(f"Inference exited with code {status}. {hint}".rstrip())
            if pending.strip():
                raise ValueError("Truncated final timing record")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()
    return rows


def progress_line(count,row,total,tile):
    stats=row["stats"]
    arm=" "+row["arm"] if "arm" in row else ""
    n=stats["prompt"]
    wall=stats["first_ns"]/1e9
    if min(stats["gpu_prefill_ns"],n,wall)<=0:
        raise ValueError("Invalid progress counters")
    print(f"Resident pass {count}/{total}{arm} · tile {tile} · {n:,} input · "
          f"first ID {wall:.3f} s · {n*1e9/stats['gpu_prefill_ns']:.1f} GPU tok/s",
          file=sys.stderr,flush=True)


def evaluation_cases():
    """Structured tasks plus deterministic long-context record lookups."""
    import random
    yield from fixtures(True)

    def question(n,index):
        g=random.Random(77322)
        rows=[]
        for i in range(n):
            section=g.choice(["South","East","West","North","Central"])
            if i==index:
                rows.append("Record MISTY-ALDER has key 91527.\n")
            else:
                rows.append(f"Record {section}-{i:05} has key {g.randrange(10000,91000)}.\n")
        return ("You will get a list of distinct records. Look up the exact key for the record named MISTY-ALDER.\n"
            +"".join(rows)+"\nWhat is the key for MISTY-ALDER? Reply with just the digits.")

    for n,pos in [(130,53),(580,63),(1810,909),(5760,2947)]:
        yield f"lookup-{n}",question(n,pos)


def local_prompts(path,raw=False):
    """Load a user's workload without using the text or filename as labels."""
    try:
        data=json.loads(path.read_text(encoding="utf-8"))
    except (OSError,ValueError,RecursionError):
        raise ValueError("Expected a readable UTF-8 JSON array of prompt strings") from None
    if not isinstance(data,list) or not 1<=len(data)<=1000:
        raise ValueError("Use a JSON list of 1 to 1000 prompts")
    requests=[]
    kind="plain" if raw else "chat"
    for i,text in enumerate(data,1):
        if not isinstance(text,str) or not text.strip() or any(0xD800<=ord(c)<=0xDFFF for c in text):
            raise ValueError(f"Entry {i} must be a nonempty Unicode string")
        requests.append((f"{kind}-{i:04d}",text))
    return requests


def is_raw(case):
    return case.startswith(("raw-","plain-"))


def format_key(case,day,effort):
    if is_raw(case):
        return "raw"
    return f"chat/{day or 'none'}/{effort}"


def inputs(args):
    prompts=args.prompts
    if args.raw_prompts and not prompts:
        raise ValueError("--raw-prompts requires --prompts")
    if args.raw_prompts and args.effort!="low" and not args.cases:
        raise ValueError("Raw prompts omit the effort header")
    lengths=args.sizes
    if lengths is None:
        lengths=[] if prompts else [32,128,512,1024,2048,4096,8192]
    if len(set(lengths))!=len(lengths) or any(n<1 or n+args.budget>args.capacity for n in lengths):
        raise ValueError('Lengths must be distinct and fit the requested token budget')
    planned=list(boundary_fixtures(lengths))
    if args.cases:
        planned.extend((k,v) for k,v in evaluation_cases() if k in args.cases)
    if prompts:
        planned.extend(local_prompts(prompts,args.raw_prompts))
    if not planned:
        raise ValueError("Select a length, a fixture or a prompt file")
    if len({label for label,_ in planned})!=len(planned):
        raise ValueError("Prompt labels must be unique within a sweep")
    limit=1000//((args.repeats+1)*(2 if args.pair else 1))
    if not limit or (args.resident and any(sum(is_raw(name)==mode for name,_ in planned)>limit for mode in (True,False))):
        raise ValueError("At most 1000 native requests per process including both arms and warm-ups. Reduce repeats, split the list or omit --resident")
    return planned


def run_batch(args,tile,requests,signature):
    """Load a single immutable session and ingest every request from row 0.

    Interleave complete rounds, including the setup round. Reusing one session
    lets a short request follow a long one without staging the checkpoint again.
    Formatting mode and storage options are fixed for the whole batch.
    """
    exe=args.exe.resolve()
    library=args.kernel.resolve()
    folder=args.target.resolve()
    resident=getattr(args,"resident",False)
    mode=["--draft",str(args.draft.resolve()),"--block","16"] if args.draft else []
    raw=is_raw(requests[0][0])
    local=any(label.startswith(("plain-","chat-")) for label,_ in requests)
    if (not resident and len(requests)!=1 or
            any(is_raw(label)!=raw for label,_ in requests)):
        raise ValueError("A batch requires one formatting mode")
    rep=args.repeats+1
    pair=getattr(args,"pair",None)
    if len(requests)*rep*(2 if pair else 1)>1000:
        raise ValueError("A resident sweep supports at most 1000 requests per process")
    with tempfile.TemporaryDirectory() as d:
        source,format_flags=prompt_source(d,[text for _,text in requests],resident or local)
        cmd=[str(exe),"generate",str(folder),source,str(args.budget),"--ids","--json",
             "--cold-prefix","--repeat",str(rep),"--kernel",str(library),
             "--capacity",str(args.capacity),"--tile",str(tile),"--date",args.date,"--effort",args.effort]
        if pair: cmd.extend(["--prefill-pair",pair])
        if args.trace_prefill:cmd.append("--trace-prefill")
        cmd.extend(format_flags)
        if raw:cmd.append("--raw")
        if not args.mapped:cmd.append("--stage-weights")
        total=len(requests)*rep*(2 if pair else 1)
        def report(count,item):progress_line(count,item,total,tile)
        records=resident_records([*cmd,*mode,*args.extra],timeout=getattr(args,"timeout",2400),
                                 notify=report if getattr(args,"progress",False) else None)
    if args.trace_prefill and any(not row.get("ingest") or row.get("tile")!=tile for row in records):
        raise ValueError("Expected a complete ingestion trace from the selected release binary")
    if pair:
        yield from experimental_pairs(records,requests,args.repeats,tile,signature,resident,pair)
    else:
        yield from split_runs(records,requests,args.repeats,tile,signature,resident)


def split_runs(records,requests,repeats,tile,signature,resident):
    width=len(requests)
    if (not width or len(records)!=width*(repeats+1) or
        any(q["iteration"]!=j or q["block"]!=(16 if signature["draft"] else 0)
            or q["device"]!=records[0]["device"] for j,q in enumerate(records))):
        raise ValueError("Unexpected request count, order, device or mode")
    for idx,(label,prompt) in enumerate(requests):
        expected=int(label[4:]) if label.startswith("raw-") else None
        runs=[sample(rec,expected) for rec in records[idx::width]]
        row=result(runs)
        row.update(case=label,device=records[0]["device"],tile=tile,
                   load_ms=records[0]["model_load_ns"]/1e6,tokenizer_ms=records[0]["tokenizer_ns"]/1e6,
                   prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                   schedule="resident" if resident else "per-case",
                   batch_width=width,batch_position=idx,first_request=idx==0)
        yield dict(**signature,**row,runs=runs)


def request_batches(requests,tiles,resident):
    if resident:
        # Raw and wrapped chat use different formatting. Alternate order to
        # reduce clock drift when collecting a shape matrix on one laptop.
        for raw in (True,False):
            subset=[p for p in requests if is_raw(p[0])==raw]
            if not subset:continue
            for index,tile in enumerate(tiles):
                yield tile,subset[::1 if index%2==0 else -1]
    else:
        for index,request in enumerate(requests):
            for tile in tiles[::1 if index%2==0 else -1]:
                yield tile,[request]


def experimental_pairs(records,requests,repeats,tile,signature,resident,kind):
    """Decode two independent schedules without pooling their warm-ups.

    Validate the native arm, order, actual settings and cache counters even
    when A and B happen to predict the same token. Compare all saved IDs,
    preserving timings when BF16 attention changes the generated sequence.
    """
    w=len(requests)
    if kind not in ("gate","attention") or not w or len(records)!=2*w*(repeats+1):
        raise ValueError("Expected complete paired runs with one warm-up per arm")
    arms={"A":[],"B":[]}
    settings=dict(tile=tile,block=16 if signature["draft"] else 0,
                  device=records[0]["device"])
    for i,rec in enumerate(records):
        rep=i//2
        trial,j=divmod(rep,w)
        other=(trial+j+i%2)%2==1
        arm="B" if other else "A"
        opts=signature["options"]
        expected=dict(**settings,iteration=i,arm=arm,trial=trial,
                      fused_gate="--fuse-mlp" in opts or (kind=="gate" and other),
                      prefill_tiled="--tile-prefill" in opts or (kind=="attention" and other))
        if any(rec.get(k)!=v for k,v in expected.items()):
            raise ValueError(f"Unexpected paired order or execution policy at {i}")
        arms[arm].append(dict(rec,iteration=rep))
    rows={}
    for arm,items in arms.items():
        label=[*signature["options"]]
        if arm=="B":label.append("--fuse-mlp" if kind=="gate" else "--tile-prefill")
        attrs=dict(signature,options=label,arm=arm,comparison=kind)
        rows[arm]=list(split_runs(items,requests,repeats,tile,attrs,resident))
    def relative(a,b,k):
        ratios=[x[k]/y[k] for x,y in zip(a["runs"][1:],b["runs"][1:],strict=True)]
        return dict(median=statistics.median(ratios),minimum=min(ratios),maximum=max(ratios),
                    faster=sum(r>1 for r in ratios),total=len(ratios))
    for j,(a,b) in enumerate(zip(rows["A"],rows["B"],strict=True)):
        if a["prompt"]!=b["prompt"] or a["case"]!=b["case"]:
            raise ValueError("Pair prompt lengths or labels differ")
        for row in (a,b):
            row.update(first_request=j==0 and row["arm"]=="A",
                       paired_ids=a["ids"]==b["ids"],pair_first=a["ids"][0]==b["ids"][0])
        b.update(pair_gpu=relative(a,b,"gpu_ms"),pair_wall=relative(a,b,"first_ms"))
        yield a
        yield b


def validate_options(flags,pair=None):
    # Permit graph options only. Silent overrides of staging, iteration,
    # format or model settings would invalidate the workload signature.
    allowed={"--simd","--strict","--base-tiles","--reuse-scales","--fuse-mlp",
             "--tile-prefill","--tile-draft","--tile-attention","--ref-attention"}
    if pair:
        allowed-={"--simd","--strict","--base-tiles","--tile-attention","--ref-attention",
                  "--fuse-mlp" if pair=="gate" else "--tile-prefill"}
    if not set(flags).issubset(allowed) or len(set(flags))!=len(flags):
        raise ValueError("Pass distinct graph flags in --extra. Use the benchmark options for session settings")


def sweep(args):
    exe=args.exe.resolve()
    library=args.kernel.resolve()
    folder=args.target.resolve()
    sizes=args.requests
    assistant=args.draft.resolve() if args.draft else None
    sig=dict(schema="blood.prefill.v1",model=folder.name,
             draft=assistant.name if assistant else "",exe_sha256=sha256_file(exe),
             kernel_sha256=sha256_file(library),manifest_sha256=sha256_file(folder/"blood.json"),
             draft_sha256=sha256_file(assistant/"blood.json") if assistant else "",
             trace_prefill=args.trace_prefill,options=args.extra,capacity=args.capacity,budget=args.budget,staged=not args.mapped)
    seen={}
    mismatches=[]
    for tile,batch in request_batches(sizes,args.tiles,getattr(args,"resident",False)):
        for row in run_batch(args,tile,batch,sig):
            row["format"]=format_key(row["case"],args.date,args.effort)
            row["parity"]=seen.setdefault((row["case"],row.get("arm")),row["ids"])==row["ids"]
            if not row["parity"]:
                mismatches.append(f"{row['case']}/{row['tile']}")
            yield row
    if mismatches:
        raise ValueError("Different greedy IDs at "+", ".join(mismatches))


def table(rows):
    print(f"{'Input':<16} {'Tile':>4} {'Tokens':>6} {'GPU t/s':>9} {'Wall t/s':>9} {'First ms':>10}"
          f" {'GPU ms':>10} {'Encode ms':>10} {'Cold ms':>10} {'Peak GB':>11}  IDs")
    for row in sorted(rows,key=lambda s:(s["prompt"],s["tile"])):
        print(f"{row['case']:<16} {row['tile']:>4} {row['prompt']:>6} {row['gpu_tps']:>9.1f} "
              f"{row['wall_tps']:>9.1f} {row['first_ms']:>10.1f} {row['gpu_ms']:>10.1f} "
              f"{row['encode_ms']:>10.3f} {row['cold_first_ms']:>10.1f} {row['peak_gb']:>11.2f}  "
              f"{'ok' if row['parity'] else 'DIFF'}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path,help="New JSONL file containing raw counters and greedy IDs")
    p.add_argument("--exe",required=True,type=Path)
    p.add_argument("--kernel",required=True,type=Path)
    p.add_argument("--target",type=Path,default=BASE/"models"/"m5-balanced")
    p.add_argument("--draft",type=Path,help="Include DFlash feature capture and assistant projection")
    p.add_argument("--sizes",type=int,nargs="*",help="Exact raw sizes. Omit with --prompts to time only your prompts.")
    p.add_argument("--prompts",type=Path,help="Local UTF-8 JSON array. The JSONL records input hashes, timing and generated IDs. Treat it as private.")
    p.add_argument("--raw-prompts",action="store_true",help="Skip Glimmer chat headers for the local file.")
    p.add_argument("--date",default="2026-12-27",help="Header date as YYYY-MM-DD, or none to match Playground. Fixed across measurements.")
    p.add_argument("--effort",choices=["low","medium","high","xhigh"],default="low")
    p.add_argument("--cases",nargs="*",default=[],choices=dict(evaluation_cases()))
    p.add_argument("--tiles",type=int,nargs="+",default=[256])
    p.add_argument("--repeats",type=int,default=3,help="Measured repeats after the setup pass")
    p.add_argument("--budget",type=int,default=1)
    p.add_argument("--capacity",type=int,default=16384)
    p.add_argument("--timeout",type=int,default=2400,help="Seconds per process including warm-up and all resident lengths.")
    p.add_argument("--trace-prefill",action="store_true",help="Save per-tile GPU, wall and plan counters for context-length analysis")
    p.add_argument("--progress",action="store_true",help="Print completed warm-up and measured requests live on stderr without token IDs.")
    p.add_argument("--resident",action="store_true",help="One process per tile and formatting mode. Cycle through shapes with prefix caches off.")
    p.add_argument("--mapped",action="store_true",help="Use memory-mapped weights")
    p.add_argument("--pair",choices=["gate","attention"],help="Interleave the default graph and one change in a single resident session. Check all generated IDs.")
    p.add_argument("--extra",action="append",default=[],help="Extra native option, e.g. --extra=--tile-attention")
    args=p.parse_args()
    if args.timeout<1:p.error("Choose a positive timeout in seconds")
    if (not 1<=args.repeats<1000 or not 1<=args.budget<args.capacity or
            any(not 16<=x<=min(1024,args.capacity) for x in args.tiles) or
            len(set(args.tiles))!=len(args.tiles)):
        p.error("Check the capacity, lengths, tile sizes, token budget and repeat count")
    try:
        validate_options(args.extra,args.pair)
        if args.date=="none":
            args.date=""
        elif date.fromisoformat(args.date).isoformat()!=args.date:
            raise ValueError("Choose a YYYY-MM-DD header date")
        args.requests=inputs(args)
    except ValueError as exc:p.error(str(exc))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    results=[]
    # Generated IDs may reveal an answer. Create the local file owner-only.
    with os.fdopen(os.open(args.output,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w") as f:
        for row in sweep(args):
            print(json.dumps(row,allow_nan=False,separators=(",",":")),file=f,flush=True)
            results.append(row)
            label=row.get("arm","")
            print(f"{row['case']} {label} tile {row['tile']}: {row['gpu_tps']:.1f} GPU tok/s, "
                  f"{row['first_ms']:.2f} ms to first ID · "
                  f"{'match' if row['parity'] else 'ID MISMATCH'}",flush=True)
    if args.pair:
        for arm in ("A","B"):
            print(f"Arm {arm}")
            table([x for x in results if x["arm"]==arm])
        for q in results:
            if q["arm"]=="A": continue
            timing=q["pair_gpu"]
            print(f"{q['case']} / {q['tile']}: paired GPU ratio {timing['median']:.3f}x"
                  f" ({timing['faster']}/{timing['total']} faster), "
                  f"full IDs {'match' if q['paired_ids'] else 'differ'}")
    else:
        table(results)


if __name__=="__main__":
    main()
