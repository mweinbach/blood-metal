#!/usr/bin/env python3
"""Run a cold-prefix comparison for the native Models sheet on this Mac.

Raw benchmark IDs stay in an individual local run folder. The Models page
sees one atomic chart, only after all three decoding modes have agreed with
their own target. Library-wide CLI results remain separate.
"""
import argparse
from datetime import date
import json
from pathlib import Path
import sys
import tempfile

from measure_blood import ROOT, BASE, PROMPTS, one, schedule, sha256_file
from bench_report import summarize, attach_quality, publish, timing_records

QUICK=("code","prose")
EXTENDED=("code","math","json","prose")
WIDTHS=(0,1,16)


def event(stage,detail,percent):
    print(json.dumps(dict(stage=stage,detail=detail,percent=round(percent,2)),
                     separators=(",",":"),allow_nan=False),flush=True)


def require_pack(models,label,network):
    """Resolve only a checkpoint explicitly listed in the current local library."""
    if (not label or label.startswith(".") or Path(label).name!=label or
            any(ord(c)<32 for c in label)):
        raise ValueError("Choose a local model from the library")
    path=models/label
    meta=path/"blood.json"
    if not meta.is_file() or meta.stat().st_size>1048576:
        raise ValueError(f"Missing pack manifest for {label}")
    doc=json.loads(meta.read_bytes())
    if not isinstance(doc,dict) or doc.get("network")!=network:
        raise ValueError(f"Checkpoint {label} has the wrong role")
    if (path/"model.safetensors").stat().st_size!=doc.get("file_bytes"):
        raise ValueError(f"Finish converting {label} before benchmarking")
    return sha256_file(meta)


def publish_session(root, folder, history):
    report=summarize(history)
    attach_quality(report,root)
    publish(folder/"report.json",report)
    records=timing_records(report)
    if len(records)!=2 or records[0]["cohort"]!=records[1]["cohort"]:
        raise ValueError("Expected one paired timing session")
    # Both results move into place together. The Lab never observes a new
    # A with an old B. A failed or cancelled run retains the previous pair.
    publish(root/"results"/"lab-latest.json",dict(schema="blood.lab-pair.v1",
            first=records[0],second=records[1],session=folder.name))
    return records


def run(args):
    if args.candidate==args.reference:
        raise ValueError("Choose two distinct targets")
    root=args.base
    models=root/"models"
    targets=[args.candidate,args.reference]
    manifests={k:require_pack(models,k,"glimmer1.5") for k in targets}
    manifests[args.draft]=require_pack(models,args.draft,"dflash2")
    if (not args.exe.is_file() or not args.kernel.is_file()):
        raise ValueError("Rebuild the Blood CLI and the local Metal library first")
    extended=args.preset=="sustained"
    cases=EXTENDED if extended else QUICK
    if any(name not in PROMPTS for name in cases):raise ValueError("Prompt set is incomplete")
    rounds=2 if extended else 1
    count=384 if extended else 128
    queue=list(schedule(targets,list(WIDTHS),cases,rounds))
    args.root=models
    args.tokens=count
    args.date=date.today().isoformat()
    args.timeout=1200
    args.trace=False
    args.tile_policy=dict(rows=7,margin=1500)
    args.options=["--kernel",str(args.kernel.resolve()),"--stage-weights"]
    cli_hash=sha256_file(args.exe)
    metallib_hash=sha256_file(args.kernel)
    folder=root/"results"/"comparisons"
    folder.mkdir(exist_ok=True,parents=True)
    session=Path(tempfile.mkdtemp(prefix="pair-",dir=folder))
    seen=[]
    with (session/"raw.jsonl").open("x")as log:
        for i,(repeat,task,profile,width) in enumerate(queue):
            label={0:"Target",1:"Auto",16:"Fork"}[width]
            event("timing",f"{i+1} / {len(queue)}   ·   {profile}   ·   {task}   ·   {label}",98*i/len(queue))
            args.target=profile
            row=one(args,task,width)
            row.update(repeat=repeat,cli_sha256=cli_hash,shader_sha256=metallib_hash,
                       token_budget=count,target_manifest=manifests[profile],
                       draft_manifest=manifests[args.draft] if width else "")
            print(json.dumps(row,separators=(",",":"),allow_nan=False),file=log,flush=True)
            seen.append(row)
    event("timing","Checking every generated token against its target",99)
    if cli_hash!=sha256_file(args.exe) or metallib_hash!=sha256_file(args.kernel):
        raise ValueError("Blood was rebuilt during measurement. Rerun with a single binary and library.")
    publish_session(root,session,seen)
    event("ready","Comparison verified and saved",100)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=BASE)
    p.add_argument("--exe",type=Path,default=ROOT/"blood-inference/blood-inference")
    p.add_argument("--kernel",type=Path,default=ROOT/"blood-model/kernels/glimmer.metal")
    p.add_argument("--draft",required=True)
    p.add_argument("--candidate",required=True)
    p.add_argument("--reference",required=True)
    p.add_argument("--preset",choices=("quick","sustained"),default="quick")
    args=p.parse_args()
    try:
        run(args)
    except KeyboardInterrupt:
        event("cancelled","Comparison cancelled",0)
        raise SystemExit(130)
    except Exception as exc:
        print(str(exc)[-1500:],file=sys.stderr)
        event("error",str(exc).splitlines()[0][:256] if str(exc) else "No measurements were published",0)
        raise SystemExit(1)


if __name__=="__main__":
    main()
