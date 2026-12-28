#!/usr/bin/env python3
"""Validate an interleaved Blood run and publish model-size and timing summaries.

One JSONL file represents one hardware/compiler/prompt cohort. The public report
contains aggregate numbers, prompt hashes and case labels. Raw IDs stay in the
local measurement log. Exactness is always relative to the same target pack.
"""
from collections import defaultdict
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import tempfile
import zlib

from measure_blood import BASE, sha256_file

SCHEMA = "blood.m5.bench.v1"
QUALITY = ("expanded", "bf16-expanded")


def check(predicate, explanation):
    if not predicate:
        raise ValueError(explanation)


def code_hash(ids):
    return hashlib.sha256(json.dumps(ids).encode("utf-8")).hexdigest()


def check_row(row):
    ids, stat = row["token_ids"],row["stats"]
    check(row["backend"]=="blood", "Only native counters are comparable")
    check(len(ids)==stat["count"]==row["tokens"] and 2<=len(ids)<=row["token_budget"],
          "Invalid count or budget")
    check(all(type(i) is int and 0<=i<202048 for i in ids), "Unexpected vocabulary index")
    check(code_hash(ids)==row["id_hash"], "Token stream digest does not match the recorded IDs")
    check(stat["decode_ns"]>0 and stat["first_ns"]>0 and not stat["reused"], "Require cold prefixes with positive timings")
    check(stat["proposed"]>=stat["accepted"]>=0 and stat["rounds"]>=0, "Bad accepted/proposed counts")
    check(stat["accepted"]+stat["rounds"]<=len(ids)-1, "Too many committed positions")
    w=row["block"]
    policy=row.get("tile_policy")
    if policy is not None:
        check(isinstance(policy,dict) and set(policy)=={"rows","margin"} and
              all(type(x) is int for x in policy.values()) and
              1<=policy["rows"]<=8 and 0<=policy["margin"]<=64000, "Invalid fork policy")
        check(not {"--branch-rows","--branch-margin","--adaptive-branch","--block"}.intersection(row["options"]),
              "Conflicting verification switches")
        primary=stat.get("path_rounds",0)
        split=stat.get("forks",0)
        taken=stat.get("diversions",0)
        extra=stat.get("alternate_matches",0)
        check(0<=taken<=split<=primary<=stat["rounds"] and taken<=extra<=stat["accepted"],
              "Branch counters disagree with accepted prefixes")
        if w!=16:
            check(not primary, "Unexpected branch round in control")
        else:
            check(primary>0 or not stat["rounds"],"Fork policy was not active in the fixed-width run")
    check(w in range(17) and bool(row["draft"])==bool(w), "Invalid assistant or verification block")
    if not w:
        check(stat["rounds"]==stat["proposed"]==0, "Target-only run claims assistant work")
    if row["rounds"]:
        steps=row["rounds"]
        check(len(steps)==stat["rounds"] and sum(s["accepted"] for s in steps)==stat["accepted"],
              "Recorded round trace disagrees with generation statistics")
        check(all(0<=s["accepted"]<s["width"]<= (w if w>1 else 16) and s["width"]>1 for s in steps),
              "Invalid verification round")


def aggregate(rows):
    stats=[x["stats"] for x in rows]
    total=lambda key:sum(z[key] for z in stats)
    visible=[x["visible_ns"]/1e6 for x in stats if x["visible_ns"]]
    n=total("count")
    units=n-len(stats)
    clock=total("decode_ns")
    if units<1 or clock<1:raise ValueError("No generation samples")
    latency=[z["first_ns"] for z in stats]
    speeds=[(z["count"]-1)*1e9/z["decode_ns"] for z in stats]
    prompt=sum(e["prompt_tokens"] for e in rows)
    first=sum(latency)
    def ratio(a,b):
        return round(a/b,3) if b else None
    return dict(
        samples=len(stats), tokens=n, decode_tokens=units, prompt_tokens=prompt,
        decode_tps=ratio(units*1e9,clock), total_tps=ratio(n*1e9,clock+first),
        gpu_prefill_tps=ratio(prompt*1e9,total("gpu_prefill_ns")),
        process_tps=ratio(n*1e9,sum(e["wall_ns"] for e in rows)),
        decode_median=round(statistics.median(speeds),3),
        decode_min=round(min(speeds),3),decode_max=round(max(speeds),3),
        first_ms=round(statistics.median(latency)/1e6,2),
        visible_ms=round(statistics.median(visible),2) if visible else None,
        peak_metal_bytes=max(z["peak_device"] for z in stats),
        accepted=total("accepted"), proposed=total("proposed"), rounds=total("rounds"),
        accepted_ratio=ratio(total("accepted"),total("proposed")),
        **{k:sum(item.get(k,0) for item in stats) for k in
           ("path_rounds","forks","diversions","alternate_matches")},
        tokens_per_round=ratio(total("rounds")+total("accepted"),total("rounds")),
        tokenizer_ms=round(statistics.median(v["header"]["tokenizer_ns"] for v in rows)/1e6,3),
        cold_load_ms=round(statistics.median(v["header"]["load_ns"] for v in rows)/1e6,3),
        weight_bytes=rows[0]["header"]["weights"],decode_ns=clock,
    )


def summarize(rows):
    check(bool(rows),"No measurements in the file")
    root=rows[0]
    same=("device","os","options","date","cli_sha256","shader_sha256","token_budget")
    manifest={}
    fixtures={}
    profiles=defaultdict(lambda:defaultdict(dict))
    seen=set()
    assistant=None
    for row in rows:
        check_row(row)
        check(row.get("tile_policy")==root.get("tile_policy"), "Cannot combine different fork policies")
        check(all(row[k]==root[k] for k in same), "Cannot combine different binaries, options, devices, dates or budgets")
        for name,signature in [(row["target"],row["target_manifest"]),(row["draft"],row["draft_manifest"])]:
            if name:
                check(Path(name).name==name and name not in (".",".."),"Use library checkpoint names")
                check(manifest.setdefault(name,signature)==signature and len(signature)==64,
                      f"The model changed during the run: {name}")
        if row["draft"]:
            assistant=assistant or row["draft"]
            check(assistant==row["draft"],"Use one assistant for every target in a comparison")
        key=(row["case"],row["repeat"])
        record=(row["prompt_hash"],row["prompt_tokens"])
        check(row["repeat"]>=0 and fixtures.setdefault(key[0],record)==record,
              "Prompt IDs or template lengths changed")
        subset=profiles[row["target"]][row["block"]]
        check(key not in subset,"Duplicate record")
        subset[key]=row
        seen.add(key)
    rounds=max(i for _,i in seen)+1
    check(rounds*len(fixtures)==len(seen),"Missing trial or prompt")
    order=sorted(profiles[root["target"]])
    check(0 in order and len(order)>1, "Include block 0 and at least one DFlash-2 mode")
    models=[]
    for name,widths in profiles.items():
        check(sorted(widths)==order and all(set(p)==seen for p in widths.values()),
              f"Incomplete matrix for {name}")
        ref=widths[0]
        check(all(rec["token_ids"]==ref[case,0]["token_ids"] for (case,_),rec in ref.items()),
              f"Greedy replay changed within {name}")
        result=[]
        counts=set()
        for block in order:
            group=widths[block]
            pending=[]
            for (case,rep),v in group.items():
                rr=ref[case,rep]["token_ids"]
                current=v["token_ids"]
                if current!=rr:
                    at=next((i for i,(a,b) in enumerate(zip(rr,current))if a!=b),min(len(rr),len(current)))
                    pending.append(dict(case=case,repeat=rep,first_difference=at))
            stats=aggregate(list(group.values()))
            counts.add(stats["weight_bytes"])
            cases={key:aggregate([row for (case,_),row in group.items() if case==key]) for key in fixtures}
            result.append(dict(block=block, exact=not pending, mismatches=pending,
                               speedup=round(stats["decode_tps"]/result[0]["decode_tps"],3) if block else 1.,
                               **stats, cases=cases))
        check(len(counts)<=2 and (not assistant or len(counts)==2),"Loaded weight totals do not match the selected roles")
        models.append(dict(model=name,manifest=manifest[name],weight_bytes=result[0]["weight_bytes"],
                           all_equal=all(m["exact"] for m in result), measurements=result))
    precision={k:root[k] for k in same if k!="options"}
    # Never put a user-local directory or a raw prompt into an exported report.
    if root.get("tile_policy"):
        check(16 in order,"Missing fixed policy measurement")
        precision["tile_policy"]=root["tile_policy"]
    precision["switches"]=[s for s in root["options"] if s.startswith("--") and s!="--kernel"]
    return dict(schema=SCHEMA,run=precision,assistant=assistant,draft_manifest=manifest.get(assistant),
                fixtures={k:dict(sha256=v, prompt_tokens=n)for k,(v,n)in fixtures.items()},
                repeats=rounds,widths=order,records=len(rows),
                exact=all(m["all_equal"] for m in models),models=models)


def attach_quality(report,root):
    """Attach only paired results and verify model identity before publishing."""
    key=None
    for model in report["models"]:
        name=model["model"]
        path=root/"models"/name/"blood.json"
        check(model["manifest"]==sha256_file(path),f"{name} was rebuilt after recording")
        doc=json.loads(path.read_text())
        check(doc["file_bytes"]==model["weight_bytes"],"Loaded byte count disagrees with pack")
        model["manifest_crc32"]=zlib.crc32(path.read_bytes())
        model["packed_bytes"]=doc["packed_bytes"]
        model["original_bytes"]=doc["source_bytes"]
        model["conversion"]=doc["conversion"]
        model["revision"]=doc.get("revision")
        score_file=root/"results"/f"expanded-{name}.json"
        model.pop('quality',None)
        if not score_file.is_file():
            continue
        result=json.loads(score_file.read_text())
        check(result["model"]==name and (result["suite"],result["teacher"])==QUALITY,
              "Expected an independent expanded BF16 evaluation")
        check((result.get("manifest_sha256"),result.get("manifest_crc32"),result.get("file_bytes"))==
              (model["manifest"],model["manifest_crc32"],model["weight_bytes"]),
              f"Missing or stale model identity for {name}; rerun the expanded quality suite")
        this=(result["fixtures_sha256"],result["tokens"])
        if not key:key=this
        check(this==key and len(key[0])==64 and key[1]>0,"Quality scores require the same held-out positions")
        for field in ("kl","top1","perplexity"):
            check(math.isfinite(result[field]) and result[field]>=0, "Invalid teacher comparison")
        check(result["top1"]<=1, "Invalid teacher agreement")
        model["quality"]={field:result[field]for field in ("tokens","fixtures_sha256","kl","top1","perplexity")}
    if report["assistant"]:
        path=root/"models"/report["assistant"]/"blood.json"
        check(report["draft_manifest"]==sha256_file(path),"The draft changed after recording")
        report["draft_crc32"]=zlib.crc32(path.read_bytes())
        draft_bytes=json.loads(path.read_text())["file_bytes"]
        check(all(m["weight_bytes"]+(draft_bytes if s["block"] else 0)==s["weight_bytes"]
                  for m in report["models"]for s in m["measurements"]), "Unexpected resident weight size")


def publish(path,document):
    data=json.dumps(document,indent=2,allow_nan=False)+"\n"
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent,prefix=".report-")as temp:
        work=Path(temp)/"report.json"
        work.write_text(data)
        work.replace(path)


def timing_records(report):
    """Publish only a complete set of paired, ID-matched runs."""
    if not report["exact"]:
        raise ValueError("ID mismatch within a checkpoint. Comparison withheld.")
    if not {0,1,16}.issubset(report["widths"]):
        raise ValueError("Include target, adaptive and block 16 for a library comparison")
    identity=hashlib.sha256(json.dumps(report,sort_keys=True).encode()).hexdigest()
    packages=[]
    for model in report["models"]:
        table={v["block"]:v for v in model["measurements"]}
        packages.append(dict(
            model=model["model"],cohort=identity,device=report["run"]["device"],
            manifest_crc32=model["manifest_crc32"],reference=table[0]["decode_tps"],adaptive=table[1]["decode_tps"],fixed=table[16]["decode_tps"],
            accepted=table[16]["accepted_ratio"],first_ms=table[16]["first_ms"],
            tile_policy=report["run"].get("tile_policy"),draft_crc32=report["draft_crc32"],
            assistant=report["assistant"],tokens=table[16]["tokens"],samples=table[16]["samples"],
            file_bytes=model["weight_bytes"],budget=report["run"]["token_budget"],equal=model["all_equal"]
        ))
    return packages


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("records",type=Path)
    p.add_argument("--root",type=Path,default=BASE)
    p.add_argument("--save",type=Path,help="Save an aggregate report without IDs or prompts")
    p.add_argument("--library",action="store_true",help="Publish per-model charts to the local Models page")
    args=p.parse_args()
    report=summarize([json.loads(line) for line in args.records.open()])
    attach_quality(report,args.root)
    print(f"{report['records']} runs · {report['run']['device']} · {report['run']['token_budget']} max tokens · "
          f"{report['repeats']} repetitions")
    print(f"{'Target':<20} {'Mode':>7} {'Token/s':>9} {'TTFT ms':>9} {'Total/s':>9} {'Speedup':>8} {'IDs':>7}")
    for model in report["models"]:
        for s in model["measurements"]:
            mode={0:"target",1:"auto"}.get(s["block"],str(s["block"]))
            if s["block"]==16 and report["run"].get("tile_policy"):
                mode="fork"+str(report["run"]["tile_policy"]["rows"])
            same="match" if s["exact"] else "DIFF"
            print(f"{model['model']:<20} {mode:>7} {s['decode_tps']:9.2f} {s['first_ms']:9.1f} "
                  f"{s['total_tps']:9.2f} {s['speedup']:7.2f}x {same:>7}")
    if args.save:
        if args.save.resolve()==args.records.resolve():p.error("Choose an output separate from raw measurements")
        publish(args.save,report)
    if not report["exact"]:
        raise SystemExit("At least one output differs. See mismatches in the report. No library update.")
    if args.library:
        try:
            packages=timing_records(report)
        except ValueError as exc:
            p.error(str(exc))
        for row in packages:
            publish(args.root/"results"/("timing-"+row["model"]+".json"),row)


if __name__=="__main__":
    main()
