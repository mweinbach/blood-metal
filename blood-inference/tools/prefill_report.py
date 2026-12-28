"""Compare cold-prefix prefill runs across tiles, checkpoints and MLX-VLM.

Pass a distinct LABEL=PATH for each experiment. Uses observed first-ID times
with the model resident, including submission overhead. Excludes the setup
sample from every process. A throughput ratio is not a quality comparison.
"""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import statistics


def summarize(row):
    native = row["schema"] == "blood.prefill.v1"
    if not native and row["schema"] != "mlx-vlm.prefill.v1":
        raise ValueError("Expected bench_prefill or measure_mlx_prefill data")
    ids=row.get("ids",[])
    if (not ids or not isinstance(ids,list) or any(type(t)!=int or t<0 for t in ids)
            or not native and len(ids)!=1):
        raise ValueError("Expected a complete native continuation or one MLX prediction")
    n = row["prompt"]
    digest = row["prompt_sha256"]
    if not isinstance(n, int) or n <= 0 or len(digest) != 64:
        raise ValueError("Invalid input length or digest")
    if row["case"].startswith("raw-"):
        expected = hashlib.sha256(b"A"+b" b"*(n-1)).hexdigest()
        if digest != expected or row["case"] != f"raw-{n}":
            raise ValueError("Raw input length or fixture hash changed")
    runs = row["runs"]
    if len(runs)<2:
        raise ValueError("No measurements after setup")
    if any(x["ids" if native else "first_id"] != (row["ids"] if native else row["ids"][0]) or
           not math.isfinite(x["first_ms"]) or x["first_ms"] <= 0 for x in runs):
        raise ValueError("Malformed timings or inconsistent first IDs")
    if native:
        for x in runs:
            if x["prompt"]!=n or x["gpu_ms"]<=0 or not math.isfinite(x["gpu_ms"]) or x["gpu_ms"]>x["first_ms"]+1:
                raise ValueError("Invalid GPU timing or token count")
    def median(name):
        return statistics.median(x[name] for x in runs[1:])
    first = median("first_ms")
    states = set()
    for sample in runs[1:]:
        states.update((sample.get("thermal_start",0),sample.get("thermal_end",0)))
    states.discard(0)
    if not states.issubset({1,2,3,4}):
        raise ValueError("Unrecognized macOS thermal state")
    pressure = ["unknown", "nominal", "fair", "serious", "critical"]
    return dict(case=row["case"], prompt=n, first_ms=first, wall_tps=n*1000/first,
                gpu_tps=n*1000/median("gpu_ms") if native else None,
                encode_ms=median("encode_ms") if native else None,
                first_id=row["ids"][0], cold_ms=runs[0]["first_ms"],
                min_ms=min(x["first_ms"] for x in runs[1:]),
                max_ms=max(x["first_ms"] for x in runs[1:]),
                thermal=[pressure[k] for k in sorted(states)],
                low_power=any(x.get("low_power") for x in runs[1:]),
                plan_builds=sum(x.get("plans",0) for x in runs[1:]),
                output_count=len(ids),
                ids_sha256=hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest(),
                samples=len(runs)-1)


def check_lookup(ids, tokenizer):
    """Check only the completed assistant-to-user message in a Glimmer reply."""
    start,message,stop,eos=(tokenizer.token_to_id(t) for t in
                            ("<|start|>","<|message|>","<|eot|>","<|end_of_text|>"))
    if None in (start,message,stop,eos):
        raise ValueError("Expected the Glimmer tokenizer for lookup verification")
    if not ids or ids[-1] not in (eos,stop) or start not in ids:
        return False
    tag=len(ids)-ids[::-1].index(start)
    if message not in ids[tag:-1]:
        return False
    content=ids.index(message,tag)
    header=tokenizer.decode(ids[tag:content],skip_special_tokens=False).strip()
    if header!="assistant to=user":
        return False
    return tokenizer.decode(ids[content+1:-1],skip_special_tokens=False).strip()=="91527"


def combine(raw, group_tiles=None, lookup_tokenizer=None):
    lookups={}
    if lookup_tokenizer is not None:
        from bench_prefill import evaluation_cases
        lookups={hashlib.sha256(prompt.encode()).hexdigest():name for name,prompt in evaluation_cases()
                 if name.startswith("lookup-")}
    cases = collections.defaultdict(dict)
    continuations = {}
    variants = {}
    lengths = {}
    labels = set()
    device = None
    for name, series in raw:
        if not name or name in labels or not series:
            raise ValueError("Use distinct experiment labels and nonempty files")
        labels.add(name)
        for r in series:
            sample = summarize(r)
            if group_tiles is not None:
                sample["regions"]=regions(r,group_tiles)
            if lookup_tokenizer is not None and r["prompt_sha256"] in lookups:
                sample["lookup"]=lookups[r["prompt_sha256"]]
                sample["correct_lookup"]=check_lookup(r["ids"],lookup_tokenizer)
            if device is None:
                device = r["device"]
            if r["device"] != device:
                raise ValueError("Compare measurements from one Metal device")
            case = sample["case"]
            # Include the chat header even if the body hashes and token counts match.
            fmt = r.get("format", "raw" if case.startswith("raw-") else "chat/2026-12-27/low")
            stamp = (sample["prompt"],r["prompt_sha256"],fmt)
            if lengths.setdefault(case, stamp) != stamp:
                raise ValueError(f"Different inputs for {case}")
            tag = name + (f"/{r['tile']}" if "tile" in r else "") + (f"/{r['arm']}" if r.get("arm") else "")
            meta = {k:v for k,v in r.items() if k in (
                "model","draft","exe_sha256","kernel_sha256","manifest_sha256","draft_sha256",
                "step","schema","schedule","comparison","arm","capacity","options","version","tile","staged","budget","trace_prefill","os")}
            if variants.setdefault(tag,meta)!=meta or tag in cases[case]:
                raise ValueError(f"Duplicate or inconsistent settings in {tag} at {case}")
            cases[case][tag] = sample
            continuations[case,tag] = r["ids"]
    if not cases:
        raise ValueError("Expected at least one prefill case")
    rows = []
    for case,runs in sorted(cases.items(),key=lambda c:c[1][next(iter(c[1]))]["prompt"]):
        if set(runs)!=set(variants):
            raise ValueError(f"Missing variant at {case}")
        first_name=next(iter(variants))
        baseline = runs[first_name]
        original=continuations[case,first_name]
        for name,d in runs.items():
            ids=continuations[case,name]
            shared=next((i for i,(a,b) in enumerate(zip(original,ids)) if a!=b),min(len(original),len(ids)))
            diverged=None if shared==len(original)==len(ids) else shared+1
            rows.append(dict(variant=name, **d, first_ratio=baseline["first_ms"]/d["first_ms"],
                             same_first_id=d["first_id"]==baseline["first_id"],
                             shared_ids=shared,first_difference=diverged,
                             same_output=(d["ids_sha256"]==baseline["ids_sha256"]
                                          if d["output_count"]==baseline["output_count"] else None)))
    return dict(schema="blood.prefill.compare.v1",device=device,experiments=variants,rows=rows)


def show(report):
    print("Median time to first ID after setup. GPU and input encoding are Blood counters.")
    for k,v in report["experiments"].items():
        label = " ".join(v.get("options",[])) or ("step="+str(v.get("step") or "default") if "step" in v else "default")
        print(f"{k}   {v['model']}   {v.get('draft') or 'target only'}   {label}")
    print(f"{'Case':<16} {'Experiment':<20} {'IDs':>6} {'GPU t/s':>8} {'Wall t/s':>9} "
          f"{'First ms':>10} {'Min':>9} {'Max':>9} {'Speedup':>8}  First ID    All IDs    Conditions")
    for q in report["rows"]:
        gpu=round(q["gpu_tps"],1) if q["gpu_tps"] else "—"
        print(f"{q['case']:<16} {q['variant']:<20} {q['prompt']:6} {gpu:>8} {q['wall_tps']:9.1f} "
              f"{q['first_ms']:10.1f} {q['min_ms']:9.1f} {q['max_ms']:9.1f} {q['first_ratio']:7.2f}×  "
              f"{q['first_id']}" + ("" if q["same_first_id"] else " differs")+
              "   "+("match" if q["same_output"] else
                      f"differ at {q['first_difference']}" if q["same_output"] is False else
                      f"lengths differ ({q['shared_ids']} shared)")+
              "   "+(", ".join(q["thermal"]) or "—")+(" · low power" if q["low_power"] else ""))
        if "correct_lookup" in q:
            print(f"  {q['lookup']}   "+("correct" if q["correct_lookup"] else "incorrect or unfinished"))
        for region in q.get("regions",()):
            print(f"  [{region['start']:>7},{region['end_exclusive']:>7}) "
                  f"{region['gpu_tps']:8.1f} GPU tok/s   "
                  f"{region['median_gpu_ms']:9.3f} ms   "
                  f"{region['tiles']:3} tiles"+("   final" if region["terminal"] else ""))


def regions(sample, count):
    """Throughput of consecutive whole tiles, including a possible short tail.

    Add GPU time within each pass, then take the median across passes. Exclude
    setup. Averages of per-tile rates overweight small, fast tiles.
    """
    from bench_prefill import verify_tiles
    if type(count)!=int or count<1:
        raise ValueError("Expected a positive number of tiles per region")
    if sample["schema"]!="blood.prefill.v1" or len(sample["runs"])<2:
        raise ValueError("Expected native setup and timed --trace-prefill records")
    prompt,tile=sample["prompt"],sample["tile"]
    trials=[]
    for run in sample["runs"][1:]:
        if not run.get("ingest"):
            raise ValueError("Missing --trace-prefill samples for "+sample["case"])
        trials.append(verify_tiles(run["ingest"],prompt,tile,round(run["gpu_ms"]*1_000_000)))
    result=[]
    for pos in range(0,len(trials[0]),count):
        group=trials[0][pos:pos+count]
        start,end=group[0]["start"],group[-1]["end"]
        ns=[sum(part["gpu_ns"] for part in row[pos:pos+count]) for row in trials]
        middle=statistics.median(ns)
        result.append(dict(start=start,end_exclusive=end,tiles=len(group),terminal=end==prompt,
                           samples=len(ns),median_gpu_ms=middle/1e6,gpu_tps=(end-start)*1e9/middle))
    return result


def export_tiles(experiments,out):
    """Raw warm-up and trial rows, preserving dispatch deltas and tail sizes."""
    import csv
    from bench_prefill import verify_tiles
    def title(s):
        return "'"+s if s.lstrip().startswith(("=","+","-","@")) else s
    columns=("variant","case","schedule","tile","tokens","trial","warmup",
             "start","end_exclusive","rows","gpu_ns","elapsed_ns","gpu_tps","builds","hits","terminal")
    writer=csv.DictWriter(out,columns)
    writer.writeheader()
    for label,items in experiments:
        for sample in items:
            if sample.get("schema")!="blood.prefill.v1":
                raise ValueError("Expected native --trace-prefill records")
            case=sample["case"]
            tile,prompt=sample["tile"],sample["prompt"]
            variant=label+("/"+sample["arm"] if sample.get("arm") else "")
            for trial,row in enumerate(sample["runs"]):
                trace=row.get("ingest")
                if not trace:
                    raise ValueError(f"No --trace-prefill samples in {variant} for {case}")
                verify_tiles(trace,prompt,tile,round(row["gpu_ms"]*1_000_000))
                for part in trace:
                    tokens=part["end"]-part["start"]
                    writer.writerow(dict(variant=title(variant),case=title(case),schedule=title(sample.get("schedule","")),
                            tile=tile,tokens=prompt,trial=trial,warmup=int(trial==0),rows=tokens,
                            start=part["start"],end_exclusive=part["end"],gpu_ns=part["gpu_ns"],
                            elapsed_ns=part["elapsed_ns"],gpu_tps=round(tokens*1e9/part["gpu_ns"],3),
                            builds=part["builds"],hits=part["hits"],terminal=int(part["terminal"])))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",nargs="+",help="Label=path.jsonl in baseline-first order")
    p.add_argument("--json",action="store_true")
    p.add_argument("--tiles-csv",type=Path,help="Export each submitted GPU prompt chunk from --trace-prefill sweeps, including setup")
    p.add_argument("--group-tiles",type=int,metavar="N",help="Show GPU speed every N contiguous prompt tiles, excluding setup. Requires --trace-prefill.")
    p.add_argument("--chart",type=Path,metavar="FIGURE.SVG",help="Export the paired per-tile chart for the longest measured case. Requires --group-tiles.")
    p.add_argument("--chart-case",metavar="CASE",help="Choose one prompt from the sweep for --chart.")
    p.add_argument("--check-lookups",type=Path,metavar="TOKENIZER.JSON",
                   help="Check completed visible answers on built-in record lookups with the local Glimmer tokenizer. Requires tokenizers.")
    p.add_argument("--same-id",action="store_true",help="Fail if the first generated token differs")
    p.add_argument("--same-output",action="store_true",help="Require equal lengths and every generated ID to match")
    args=p.parse_args()
    experiments=[]
    for item in args.input:
        name,sep,file=item.partition("=")
        if not sep:
            p.error("Expected LABEL=PATH")
        with Path(file).open() as f:
            experiments.append((name,[json.loads(x) for x in f if x.strip()]))
    oracle=None
    if args.check_lookups is not None:
        from tokenizers import Tokenizer
        oracle=Tokenizer.from_file(str(args.check_lookups))
    report=combine(experiments,args.group_tiles,oracle)
    if args.chart_case and not args.chart:
        p.error("--chart-case requires --chart")
    if args.chart:
        from prefill_chart import paired_chart
        figure=paired_chart(report,args.chart_case)
        with args.chart.open("x",encoding="utf-8") as target:
            target.write(figure)
    if args.tiles_csv:
        import io
        rows=io.StringIO(newline="")
        export_tiles(experiments,rows)
        with args.tiles_csv.open("x",encoding="utf-8",newline="") as sink:
            sink.write(rows.getvalue())
    if args.json:
        print(json.dumps(report,allow_nan=False))
    else:
        show(report)
    if args.same_output and any(q["same_output"] is not True for q in report["rows"]):
        raise SystemExit("Generated continuations or lengths differ between variants")
    if args.same_id and any(not q["same_first_id"] for q in report["rows"]):
        raise SystemExit("Greedy first IDs differ between experiments")
    if oracle is not None:
        scored=[q for q in report["rows"] if "correct_lookup" in q]
        if not scored:
            raise SystemExit("No recognized lookup fixture hashes")
        if any(not q["correct_lookup"] for q in scored):
            raise SystemExit("A record lookup was wrong or unfinished")


if __name__ == "__main__":
    main()
