#!/usr/bin/env python3
"""Token-by-token A/B of two local Blood engine builds on the same weights.

Both the split prompt and the partially filled final tile must be correct.
Record every greedy ID and the unsummarized timing counters. Do not include
prompt text or rendered model answers in the results.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / ".blood-inference" / "models"


def fixtures(extended=False):
    yield "short", "A box contains two red socks and three blue socks. What fraction are blue? Simplify."
    yield "boundary", "Create a list of the names mentioned below.\n" + (
        "We tested a new lookup table on Friday. Clara and Omar reviewed the revised patch.\n"*8
    )
    yield "code", ("Complete the last line, then explain the invariant.\n" +
        "".join(f"def index_{i}(values, fallback=None):\n    return values[{i}] if len(values) > {i} else fallback\n\n"
                for i in range(17)) + "def index_17(values, fallback=None):\n")
    yield "window", ("Name the author and the value of the final record.\n"+
        "".join(f"Entry {i:03}: Sample {(i*151)%223}, read by {['Sam','Lou','Mia','Jo'][i%4]} on a clear afternoon.\n" for i in range(134))
        + "Please answer in one sentence.")
    yield "unicode", "Переведи только последнюю фразу на немецкий.\n" + (
        "☕️ 本の中に葉が一枚挟まっていた。\n"*18)+"Привет, я нашла книгу!"

    if extended:
        # Cross both sliding cache rings, including rejected tail positions.
        for lines in (59,257,530):
            label=["East","North","South","West"]
            yield f"register-{lines}", (
                "Read the following tide register and locate its final station.\n"
                + "".join(f"Station {i:04}: survey by {label[i%4]}, tide {(i*11+5)%17} m.\n" for i in range(lines))
                + "Continue for 16 lines. Use the repeating direction order.")
        yield "stress-code", (
            "Complete entry_159. Include a short test for an empty list.\n"
            + "".join(f"def entry_{i}(a):\n    if len(a) > {i}:\n        return a[{i}]\n    return None\n\n" for i in range(159))
            + "def entry_159(a):\n")


def boundary_fixtures(sizes):
    # Single alphabetic units separated by one space. The measured count
    # below is authoritative in case a different tokenizer merges units.
    for length in dict.fromkeys(sizes):
        if not 1<=length<=131072:
            raise ValueError("Fixture lengths must be 1 through 131072")
        yield f"raw-{length}", "A"+" b"*(length-1)


def prompt_source(directory, texts, resident=False):
    """Return one short argument or a UTF-8 JSON file for long / batched inputs."""
    if not texts:
        raise ValueError("Provide at least one prompt")
    if len(texts)==1 and not resident and "\0" not in texts[0] and len(texts[0].encode())<65536:
        return texts[0],[]
    path=Path(directory).resolve()/"prompts.json"
    path.write_text(json.dumps(texts,ensure_ascii=False),encoding="utf-8")
    return str(path),["--prompt-list"]


def _shader(cwd, selected):
    path = cwd/"blood-model/kernels/glimmer.metal"
    for pos,key in enumerate(selected[:-1]):
        if key=="--kernel":
            path = cwd/selected[pos+1]
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original",type=Path)
    parser.add_argument("changed",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--model",type=Path,default=WEIGHTS/"target-m5")
    parser.add_argument("--changed-model",type=Path,help="Optional equivalent checkpoint in a different storage layout")
    parser.add_argument("--draft",type=Path,default=WEIGHTS/"m5-dflash-qat")
    parser.add_argument("--kernel-a",type=Path,help="Metal source to run with original")
    parser.add_argument("--kernel-b",type=Path)
    parser.add_argument("--width",type=int,default=16,choices=[0,*range(2,17)])
    parser.add_argument("--width-b", type=int, choices=[0,*range(2,17)],
                        help="Override verification width on side B. Set --width 0 --width-b 16 for target vs DFlash-2.")
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--budget",type=int,default=64)
    parser.add_argument("--extended",action="store_true",help="Also run long-context cache and tail trials")
    parser.add_argument("--only",nargs="+",choices=dict(fixtures(True)))
    parser.add_argument("--strict",action="store_true")
    fixtures_mode=parser.add_argument_group("prompt ingest")
    fixtures_mode.add_argument("--raw-sizes",type=int,nargs="+",metavar="N",
                               help="Compare unwrapped raw sequences at these lengths instead of chat tasks")
    parser.add_argument("--arg-a",action="append",default=[],help="One extra native argument, e.g. --arg-a=--base-tiles")
    parser.add_argument("--arg-b",action="append",default=[],help="One extra native argument, e.g. --arg-b=--fuse-mlp")
    args=parser.parse_args()
    if args.raw_sizes and (args.only or args.extended):
        parser.error("Choose raw sizes or chat tasks")
    prompts=(list(boundary_fixtures(args.raw_sizes)) if args.raw_sizes
             else list(fixtures(args.extended or bool(args.only))))
    if not 1<=args.repeats<=1000 or not 1<=args.budget<=8192:
        parser.error("repeats must be 1..1000 and budget 1..8192")
    if args.raw_sizes and max(args.raw_sizes)+args.budget>131072:
        parser.error("Reserve output positions within the 128K fixture budget")
    import tempfile
    with args.output.open("x") as f, tempfile.TemporaryDirectory() as working:
        results={}
        for case,prompt in prompts:
            if args.only and case not in args.only:continue
            source,format_flags=prompt_source(working,[prompt])
            for label,exe,shader in [
                    ("original",args.original,args.kernel_a),
                    ("changed",args.changed,args.kernel_b)][::1 if len(results)%4==0 else -1]:
                cwd=ROOT
                if shader:
                    cwd=Path(working)/label
                    dst=cwd/"blood-model/kernels/glimmer.metal"
                    dst.parent.mkdir(parents=True,exist_ok=True)
                    dst.write_bytes(shader.read_bytes())
                checkpoint=args.changed_model if label=="changed" and args.changed_model else args.model
                cmd=[str(exe.resolve()),"generate",str(checkpoint.resolve()),source,str(args.budget),*format_flags,
                     "--ids","--json","--cold-prefix","--repeat",str(args.repeats),"--date","2026-12-27"]
                width=args.width_b if label=="changed" and args.width_b is not None else args.width
                if args.raw_sizes:cmd.append("--raw")
                if width:cmd.extend(["--draft",str(args.draft.resolve()),"--block",str(width)])
                if args.strict:cmd.append("--strict")
                selected=args.arg_a if label=="original" else args.arg_b
                if args.raw_sizes and "--capacity" not in selected and int(case[4:])+args.budget>8192:
                    cmd.extend(["--capacity",str(int(case[4:])+args.budget)])
                cmd.extend(selected)
                process=subprocess.run(cmd,cwd=cwd,text=True,capture_output=True,timeout=1800)
                if process.returncode:raise RuntimeError(process.stdout[:170]+process.stderr[:240])
                runs=[json.loads(l) for l in process.stdout.splitlines()]
                if len(runs)!=args.repeats:raise ValueError(f"Missing measurements for {case}")
                for d in runs:
                    d.pop("output")
                    d["options"]=selected
                    if not d["ids"] or len(d["ids"])!=d["stats"]["tokens"] or d["stats"]["reused"]:
                        raise ValueError(f"Missing IDs or a cached prompt in {case}")
                    if args.raw_sizes and d["stats"]["prompt"]!=int(case[4:]):
                        raise ValueError(f"Tokenizer length for {case} changed to {d['stats']['prompt']}")
                    d.update(case=case,variant=label,
                             model=checkpoint.name,assistant=args.draft.name if width else "",verify_rows=width,
                             shader_sha256=hashlib.sha256(_shader(cwd,selected).read_bytes()).hexdigest(),
                             cli_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                             prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
                    print(json.dumps(d,separators=(",",":")),file=f,flush=True)
                if any(d["ids"]!=runs[0]["ids"] for d in runs):
                    raise ValueError(f"Greedy IDs changed across repeated requests in {case}/{label}")
                results[case,label]=runs
                warm=runs[1:] or runs
                print(case,label,runs[0]["stats"]["prompt"],"first %.1fms, warm %.1fms, GPU %.1fms"%(
                    runs[0]["stats"]["first_ns"]/1e6,
                    statistics.median(d["stats"]["first_ns"] for d in warm)/1e6,
                    statistics.median(d["stats"]["gpu_prefill_ns"] for d in warm)/1e6), flush=True)
        errors=0
        for case,_ in prompts:
            if (case,"original") not in results:continue
            left,right=[results[case,label][0]["ids"] for label in ("original","changed")]
            if left==right:
                print(case,len(left),"identical")
            else:
                mismatch=next((i for i,(x,y) in enumerate(zip(left,right)) if x!=y),min(len(left),len(right)))
                print(case,"first mismatch at generated token",mismatch)
                errors+=1
        if errors:raise SystemExit(1)


if __name__=="__main__":
    main()
