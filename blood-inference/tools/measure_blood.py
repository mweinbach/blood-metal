#!/usr/bin/env python3
"""Repeatable, local end-to-end runs of a release build. Does not import MLX."""
import argparse
import ast
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / ".blood-inference"
# Use the same prompts as the independent reference measurement, without
# requiring its optional libraries.
PROMPTS = ast.literal_eval(next(item.value for item in ast.parse(
    Path(__file__).with_name("measure_mlx.py").read_text()).body
    if isinstance(item, ast.Assign) and item.targets[0].id == "PROMPTS"))


def fields(line):
    return {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)(?=\s|$)", line)}


def round_fields(line):
    """Only store counters, excluding the proposed and verified ID arrays.

    Old workers have no gap vector. The current selector reports verified
    primary rows in integer thousandths, reserving 65535 for an absent rival.
    """
    row = fields(line)
    if "gaps=" in line:
        match = re.search(r"\bgaps=(\[[0-9, ]*\])(?=\s|$)", line)
        if not match:
            raise ValueError("Malformed primary path score trace")
        scores = json.loads(match.group(1))
        length = row["primary"]
        rank = row["first_miss_rank"]
        kept = row["primary_count"]
        fork = row["fork"]
        b = bool(row["diverted"])
        # Older single-alternate traces omit the route descriptor. Paths
        # occupy disjoint slices of the same tile but share logical positions.
        width = row["width"]
        root = row.get("root",fork)
        extra = row.get("extra",0)
        tier = row.get("extra_rank",0)
        start = row.get("extra_row",width)
        winner = row.get("winner",int(b))
        stop = width if winner == 2 else start
        base = start if winner == 2 else length
        if (not 1 <= kept <= length <= width <= 16 or not 0 <= fork < length or
                row["diverted"] not in (0,1) or not 0 <= root < length or
                (root == 0) != (width == length) or winner not in (0,1,2) or b != bool(winner) or
                (not extra and (tier or start != width or winner == 2)) or
                (extra and (not root or not root <= extra < length or not length < start < width or
                            tier not in (2,3) or (extra == root) != (tier == 3))) or
                fork != (extra if winner == 2 else root) or
                (len(scores) != length-1 and (scores or fork or rank)) or
                any(type(value) is not int or not (0 <= value <= 64000 or value == 65535)
                    for value in scores) or rank not in (0,2,3,4) or
                (scores and (rank == 0) != (kept == length)) or
                (fork and scores[fork-1] != row["margin"]) or
                (b and (rank != (tier if winner==2 else 2) or kept != fork or not fork
                        or not fork <= row["accepted"] < fork+stop-base)) or
                (not b and row["accepted"] + 1 != kept)):
            raise ValueError("Inconsistent primary path counters")
        row["gaps"] = scores
    return row

def verify_mode(block, policy):
    """Expand the recorded fixed-tile policy only on compatible rows."""
    if not policy or block != 16:
        return []
    return ["--branch-rows", str(policy["rows"]), "--branch-margin", str(policy["margin"])]

def one(args, case, block):
    target = (args.root / args.target).resolve()
    draft = (args.root / args.draft).resolve()
    cmd = [str(args.exe.resolve()), "generate", str(target), PROMPTS[case], str(args.tokens), "--ids", "--date", args.date]
    if block:
        cmd.extend(["--draft", str(draft), "--block", "auto" if block == 1 else str(block)])
    policy=getattr(args,"tile_policy",None)
    cmd.extend(verify_mode(block,policy))
    if args.trace:
        cmd.append("--trace")
    cmd.extend(args.options)
    started = time.monotonic_ns()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=args.timeout)
    wall_ns = time.monotonic_ns() - started
    if proc.returncode:
        raise RuntimeError(f"{proc.returncode} {proc.stderr[-2000:]} {proc.stdout[-800:]}")
    lines = proc.stdout.splitlines()
    end = next(i for i, line in enumerate(lines) if line.startswith("first_ns="))
    header = fields(lines[0])
    stats = fields(lines[end])
    ids = json.loads(lines[end+1])
    if len(ids) != stats["count"] or not 1 <= len(ids) <= args.tokens:
        raise RuntimeError("Token budget or token accounting mismatch")
    rounds = [round_fields(line) for line in lines[1:end] if line.startswith("round=")]
    if rounds:
        if sum(r["accepted"] for r in rounds) != stats["accepted"]:
            raise RuntimeError("Acceptance totals differ")
        if any(r["accepted"] < 0 or r["accepted"] >= r["width"] or not 2 <= r["width"] <= (16 if block == 1 else block) for r in rounds):
            raise RuntimeError("Invalid verified prefix length")
    return dict(
        backend="blood", device=lines[0].split(" weights=")[0].removeprefix("device="),
        os=platform.mac_ver()[0], block=block, prompt_tokens=header["prompt"],
        tokens=len(ids), ttft_ms=stats["first_ns"] / 1e6,
        decode_tps=(len(ids)-1)*1e9 / max(stats["decode_ns"], 1),
        total_tps=len(ids)*1e9/(stats["decode_ns"]+stats["first_ns"]),
        wall_ns=wall_ns, header=header, stats=stats, token_ids=ids, rounds=rounds,
        prompt_hash=hashlib.sha256(PROMPTS[case].encode()).hexdigest(),
        id_hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        accepted_frac=stats["accepted"]/max(1,stats["proposed"]),
        adaptive=block == 1, case=case, target=args.target, draft=args.draft if block else None,
        options=args.options, tile_policy=policy, date=args.date, recorded=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    )


def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda:f.read(1<<20),b""):
            h.update(data)
    return h.hexdigest()


def rotate(items, shift):
    shift=shift%len(items)
    return items[shift:]+items[:shift]


def schedule(profiles, blocks, cases, repeats):
    """Rotate precision and width order so the new recipe doesn't always run last."""
    for rep in range(repeats):
        prompts=rotate(cases,rep)
        for j,case in enumerate(prompts):
            models=rotate(profiles,rep+j)
            for k,target in enumerate(models):
                widths=blocks[::1 if (rep+j+k)%2==0 else -1]
                for block in widths:
                    yield rep,case,target,block


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=ROOT / "blood-inference/blood-inference")
    p.add_argument("--root", type=Path, default=BASE / "models")
    p.add_argument("--output", type=Path, default=BASE / "results/native.jsonl")
    p.add_argument("--target", default="m5-balanced")
    p.add_argument("--profiles", nargs="+",help="Interleaved target pack names. Overrides --target")
    p.add_argument("--date", default="2026-12-27")
    p.add_argument("--draft", default="m5-dflash-qat")
    p.add_argument("--blocks", type=int, choices=range(17), nargs="+", default=[0, 4, 8, 16],
                   help="0 for target, 1 for adaptive, 2–16 for fixed blocks")
    p.add_argument("--cases", nargs="+", default=list(PROMPTS)[:4], choices=list(PROMPTS))
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--fork", type=int, nargs=2, metavar=("ROWS","MARGIN"),
                   help="Use alternative rows for fixed width 16 only. Target and auto stay unchanged.")
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("options", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if args.options[:1] == ["--"]:
        args.options = args.options[1:]
    args.tile_policy=None
    if args.fork:
        rows,margin=args.fork
        if not (1<=rows<=8 and 0<=margin<=64000 and 16 in args.blocks):
            p.error("--fork needs 1–8 rows, a margin of 0–64000 and fixed width 16")
        if set(args.options).intersection({"--branch-rows","--branch-margin","--adaptive-branch","--block"}):
            p.error("Provide one verification policy with --fork")
        args.tile_policy=dict(rows=rows,margin=margin)
    targets=args.profiles or [args.target]
    if args.repeats<1 or args.tokens<2 or args.timeout<=0:
        p.error("Use a positive repeat count and timeout, and at least two generated tokens")
    for series,items in [("target",targets),("block",args.blocks),("case",args.cases)]:
        if len(set(items))!=len(items):
            p.error(f"Duplicate {series} in the benchmark")
    if args.output.exists():
        p.error(f"Result file already exists. Choose a new --output path for {args.output}.")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.options and args.options.count("--kernel")>1:
        p.error("Specify the shader once")
    kernel = ROOT/"blood-model/kernels/glimmer.metal"
    if "--kernel" in args.options:
        at=args.options.index("--kernel")
        if at+1==len(args.options):
            p.error("Provide a path after --kernel")
        kernel=ROOT/args.options[at+1]
    provenance=dict(cli_sha256=sha256_file(args.exe),shader_sha256=sha256_file(kernel),
                    token_budget=args.tokens)
    manifests={name:sha256_file(args.root/name/"blood.json")
               for name in [*targets,*([args.draft] if any(args.blocks) else [])]}
    sequence=schedule(targets,args.blocks,args.cases,args.repeats)
    with args.output.open("x") as f:
        for repeat,case,name,width in sequence:
            args.target=name
            run=one(args,case,width)
            run.update(provenance,repeat=repeat,target_manifest=manifests[name],
                       draft_manifest=manifests[args.draft] if width else "")
            print(json.dumps(run,separators=(",",":")),file=f,flush=True)
            print(name,case,repeat,width,run["tokens"],round(run["decode_tps"],2),
                  round(run["ttft_ms"],2),round(run["accepted_frac"],3),run["id_hash"][:12],flush=True)


if __name__ == "__main__":
    main()
