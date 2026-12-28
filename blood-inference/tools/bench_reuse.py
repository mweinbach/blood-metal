#!/usr/bin/env python3
"""Check repeated prompts and edits against independent greedy generation.

Each process loads one pack, then runs a list of requests in order. The
reference disables both tokenization and KV reuse. A full hit reuses only
the first prediction. Check every remaining generated ID against the cold
run. No prompt text, rendered responses, IDs or absolute paths are saved.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import tempfile

from compare_decode import boundary_fixtures, fixtures
from measure_blood import BASE, ROOT, sha256_file


def workloads(sizes, names, repeats, edits):
    cases = list(boundary_fixtures(sizes))
    cases.extend((k, v) for k, v in fixtures(True) if k in names)
    for case, prompt in cases:
        yield case, "initial", prompt
        for _ in range(repeats):
            yield case, "repeat", prompt
        if edits:
            if case.startswith("raw-"):
                # Preserve the number of BPE tokens at the window boundary.
                yield case, "edit", prompt[:-2]+" c" if len(prompt)>1 else "Z"
                yield case, "append", prompt+" e f g"
            else:
                yield case, "edit", prompt+" Briefly."
                yield case, "append", prompt+"\nAnswer the original question in one sentence."
            yield case, "restore", prompt


def check(record, expected, cached, reference):
    s=record["stats"]
    n, used, new=s["prompt"], s["reused"], s["prefilled"]
    ids=record["ids"]
    if n<=0 or not ids or len(ids)!=s["tokens"] or n!=new+used or not 0<=used<=n:
        raise ValueError("Inconsistent prompt or output counts")
    if (min(s["first_ns"],s["prefill_ns"])<=0 or s["encoded_ns"]<0 or
            s["encoded_ns"]>s["first_ns"] or s["prefill_ns"]>s["first_ns"] or
            (s["visible_ns"] and s["visible_ns"]<s["first_ns"]) or s["decode_ns"]<0 or not 0<=s["tokenizer_hits"]<=n):
        raise ValueError("Invalid encoding or first-ID timing")
    if expected is not None and n!=expected:
        raise ValueError(f"Expected {expected} tokens, got {n}")
    if reference is not None and ids!=reference:
        at=next((k for k,pair in enumerate(zip(ids,reference)) if pair[0]!=pair[1]),
                min(len(ids),len(reference)))
        raise ValueError(f"First divergent output ID at offset {at}")
    if not cached and (used or s["tokenizer_hits"]):
        raise ValueError("Reference accidentally used a prefix hit")
    if new and s["gpu_prefill_ns"]<=0:
        raise ValueError("Missing GPU time for new tokens")
    if not new and s["gpu_prefill_ns"]!=0:
        raise ValueError("GPU ingest recorded for a fully cached prompt")
    digest=hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()
    return dict(prompt=n, reused=used, new=new, tokenizer_hits=s["tokenizer_hits"],
                first_us=s["first_ns"]/1e3, visible_us=s["visible_ns"]/1e3 if s["visible_ns"] else None,
                gpu_ms=s["gpu_prefill_ns"]/1e6, encode_us=s["encoded_ns"]/1e3,
                completion=s["tokens"],decode_ms=s["decode_ns"]/1e6,ids_sha256=digest)


def execute(cmd):
    run=subprocess.run(cmd,text=True,capture_output=True,cwd=ROOT,timeout=3600)
    if run.returncode:
        raise RuntimeError((run.stderr or run.stdout)[-360:])
    return [json.loads(line) for line in run.stdout.splitlines() if line]


def compare(args):
    requests=list(workloads(args.sizes,args.cases,args.repeats,args.edits))
    if not 1<=len(requests)<=1000:
        raise ValueError("Choose 1..1000 requests including repeats")
    # A replay can follow an edited request. Keep the order unchanged in
    # the live session. Check each distinct cold prefix exactly once.
    seen={}
    cold=[]
    for _,_,prompt in requests:
        if prompt not in seen:
            seen[prompt]=len(cold)
            cold.append(prompt)
    with tempfile.TemporaryDirectory() as tmp:
        source=Path(tmp)/"batch.json"
        cmd=[str(args.exe.resolve()),"generate",str(args.target.resolve()),str(source),
             str(args.budget),"--prompt-list","--ids","--kernel",str(args.kernel.resolve()),
             "--capacity",str(args.capacity),"--date","2026-12-27","--tile",str(args.tile)]
        if not args.mapped:
            cmd.append("--stage-weights")
        if args.draft:
            cmd.extend(["--draft",str(args.draft.resolve())])
            if args.linear:
                cmd.extend(["--block","16"])
        if args.raw:
            cmd.append("--raw")
        source.write_text(json.dumps(cold,ensure_ascii=False))
        ref=execute([*cmd,"--cold-prefix"])
        source.write_text(json.dumps([x[2] for x in requests],ensure_ascii=False))
        live=execute(cmd)
    if len(live)!=len(requests) or len(ref)!=len(cold):
        raise ValueError("Incomplete CLI output")
    for i,v in enumerate(ref):
        if v["iteration"]!=i:
            raise ValueError("Cold request order changed")
        check(v,None,False,None)
    rows=[]
    for idx, ((label,kind,prompt), event) in enumerate(zip(requests,live)):
        base=ref[seen[prompt]]
        if event["iteration"]!=idx or base["device"]!=event["device"]:
            raise ValueError("Unexpected request or Metal device")
        num=int(label[4:]) if args.raw and label.startswith("raw-") else None
        if num is not None and kind=="append":
            num+=3
        original=check(base,num,False,None)
        try:
            sample=check(event,original["prompt"],True,base["ids"])
        except ValueError as error:
            raise ValueError(f"{label} {kind} at request {idx}, reused {event['stats']['reused']}: {error}") from error
        rows.append(dict(case=label,mode=kind,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                         first_cold_ms=original["first_us"]/1000,**sample))
    return dict(schema="blood.reuse.v1",linear=args.linear,edits=args.edits,repeats=args.repeats,device=live[0]["device"],model=args.target.name,
                draft=args.draft.name if args.draft else "",block=live[0]["block"],
                branch_rows=live[0].get("branch_rows"),branch_margin=live[0].get("branch_margin"),
                exe_sha256=sha256_file(args.exe),kernel_sha256=sha256_file(args.kernel),
                manifest_sha256=sha256_file(args.target/"blood.json"),
                draft_sha256=sha256_file(args.draft/"blood.json") if args.draft else "",
                budget=args.budget,capacity=args.capacity,tile=args.tile,raw=args.raw,staged=not args.mapped,
                rows=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--exe",type=Path,default=ROOT/"blood-inference"/"blood-inference")
    p.add_argument("--kernel",required=True,type=Path)
    p.add_argument("--target",type=Path,default=BASE/"models"/"m5-balanced")
    p.add_argument("--draft",type=Path)
    p.add_argument("--linear",action="store_true",help="Force a linear DFlash verification round")
    p.add_argument("--mapped",action="store_true")
    p.add_argument("--raw",action="store_true",help="Skip chat formatting, producing exact --sizes lengths")
    p.add_argument("--edits",action="store_true",help="Modify, extend and restore the prompt after repeats")
    p.add_argument("--require-hit",action="store_true",help="Fail if a repeat cannot rewind both sliding caches")
    p.add_argument("--budget",type=int,default=64)
    p.add_argument("--tile",type=int,default=256)
    p.add_argument("--capacity",type=int,default=16384)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--sizes",type=int,nargs="*",default=[128,2304,4096,8192])
    p.add_argument("--cases",nargs="*",default=[],choices=dict(fixtures(True)))
    args=p.parse_args()
    if (not 1<=args.budget<=8192 or not 1<=args.repeats<=100 or not 16<=args.tile<=1024
            or args.capacity<args.tile or any(n+args.budget+(3 if args.edits else 0)>args.capacity
                                              for n in args.sizes)):
        p.error("Check completion budget, tile or repeat count")
    if not args.sizes and not args.cases:
        p.error("Select a length or fixture")
    if args.linear and not args.draft:
        p.error("--linear requires an assistant")
    if args.output.exists():
        p.error("Choose a new result file")
    report=compare(args)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x")as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    for case in dict.fromkeys(q["case"] for q in report["rows"]):
        rows=[q for q in report["rows"] if q["case"]==case and q["mode"]=="repeat"]
        ms=statistics.median(q["first_us"] for q in rows)/1000
        shared=min(q["reused"] for q in rows)
        print(f'{case:<16} {rows[0]["prompt"]:5} IDs   cold {rows[0]["first_cold_ms"]:8.2f} ms'
              f'   repeat {ms:9.4f} ms  min reused {shared}  outputs matched')
    if args.require_hit and any(q["mode"]=="repeat" and q["new"] for q in report["rows"]):
        raise SystemExit("A repeat fell outside the live prefix. Check token budget, capacity and tile.")


if __name__=="__main__":
    main()
