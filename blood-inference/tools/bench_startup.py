#!/usr/bin/env python3
"""Measure model open, first request, and subsequent requests separately.

Each trial starts a fresh process. Repeat requests use cold prompt prefixes,
but keep the session, weights, library and command queue. Never flush OS
caches. Pair both read paths on the same local checkpoint and token IDs.
"""
import argparse
import collections
import json
from pathlib import Path
import statistics
import subprocess
import time

from measure_blood import BASE, ROOT, PROMPTS, sha256_file
from bench_report import code_hash


def summarize(rows):
    tables = collections.defaultdict(list)
    for row in rows:
        tables[row["storage"], row["iteration"] == 0].append(row)
    print("Storage      session     n     open ms    TTFT ms   open+TTFT     decode/s   first text*")
    for (mode, fresh), batch in sorted(tables.items()):
        def median(field):
            values = [x[field] / 1e6 for x in batch if x[field] > 0]
            return f"{statistics.median(values):8.1f}" if values else "       —"
        rate = sum(x["tokens"] - 1 for x in batch) * 1e9 / max(1, sum(x["decode_ns"] for x in batch))
        print(f"{mode:12s} {'new' if fresh else 'warm':7s} {len(batch):5}    {median('open_ns')}  "
              f"{median('first_ns')}    {median('open_first_ns')}     {rate:8.2f}     {median('visible_ns')}")
    print("* Median visible text from request start among responses with visible text. Times in ms.")


def validate_result(row, mode, i, expected):
    if row["iteration"] != i or row["stage_weights"] != (mode == "staged"):
        raise ValueError("Unexpected load policy or iteration")
    st = row["stats"]
    ids = row["ids"]
    if st["reused"] or len(ids) != st["tokens"] or not ids:
        raise ValueError("Missing token IDs or a cached prefix in a cold-prefix test")
    if expected is not None and expected != ids:
        raise ValueError(f"Output IDs changed under {mode} (iteration {i})")
    load = row["model_load_ns"] + row["tokenizer_ns"] if i == 0 else 0
    return dict(storage=mode, iteration=i, device=row["device"], model_bytes=row["weights"],
                workspace=row["workspace"], prompt=st["prompt"], tokens=st["tokens"],
                tokenizer_ns=row["tokenizer_ns"] if i == 0 else 0, open_ns=load,
                open_first_ns=load+st["first_ns"], first_ns=st["first_ns"], visible_ns=st["visible_ns"],
                gpu_prefill_ns=st["gpu_prefill_ns"], decode_ns=st["decode_ns"],
                gpu_decode_ns=st["gpu_decode_ns"], id_hash=code_hash(ids),
                rows_built=st["plan_builds"], peak_device_bytes=st["peak_device_bytes"])


def measure(a):
    options = ["--kernel", str(a.kernel.resolve())] if a.kernel else []
    command = [str(a.exe.resolve()), "generate", str((a.root/a.target).resolve()), PROMPTS[a.case],
               str(a.tokens), "--date", a.date, "--repeat", str(a.requests),
               "--cold-prefix", "--ids", "--json", *options]
    if a.draft:
        command += ["--draft", str((a.root/a.draft).resolve()), "--block", "16"]
    if a.raw:
        command.append("--raw")
    meta = dict(target=a.target, draft=a.draft or None, case=a.case, raw=a.raw, date=a.date,
                binary=sha256_file(a.exe), shader=sha256_file(a.kernel or ROOT/"blood-model/kernels/glimmer.metal"),
                target_hash=sha256_file(a.root/a.target/"blood.json"),
                draft_hash=sha256_file(a.root/a.draft/"blood.json") if a.draft else None)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    rows, expected = [], None
    modes = ["mapped", "staged"]
    with a.output.open("x") as f:
        for trial in range(a.trials):
            for mode in (modes[::1 if trial % 2 == 0 else -1]):
                begin = time.perf_counter_ns()
                p = subprocess.run(command+(["--stage-weights"] if mode=="staged" else []),
                                   cwd=ROOT, text=True, capture_output=True, timeout=a.timeout)
                wall = time.perf_counter_ns()-begin
                if p.returncode:
                    raise RuntimeError((p.stderr+p.stdout)[-600:])
                records = [json.loads(line) for line in p.stdout.splitlines()]
                if len(records) != a.requests:
                    raise ValueError("Unexpected number of generations")
                for i, record in enumerate(records):
                    row = validate_result(record, mode, i, expected)
                    if expected is None:
                        expected = record["ids"]
                    row.update(meta, trial=trial, process_ns=wall if i==0 else 0)
                    print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
                    rows.append(row)
                print(f'{trial} {mode:7} open to first token {rows[-a.requests]["open_first_ns"]/1e6:.2f} ms {row["id_hash"][:10]}',flush=True)
    summarize(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe",type=Path,default=ROOT/"blood-inference/blood-inference")
    p.add_argument("--root",type=Path,default=BASE/"models")
    p.add_argument("--target",default="m5-balanced")
    p.add_argument("--draft",default="m5-dflash-qat",help="Pass an empty name for target only")
    p.add_argument("--date",default="2026-12-27")
    p.add_argument("--tokens",type=int,default=96)
    p.add_argument("--trials",type=int,default=4)
    p.add_argument("--requests",type=int,default=2)
    p.add_argument("--case",choices=PROMPTS,default="code")
    p.add_argument("--timeout",type=float,default=300)
    p.add_argument("--kernel",type=Path)
    p.add_argument("--raw",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.trials<1 or args.requests<1 or args.tokens<2 or args.timeout<=0:
        p.error("Specify a positive number of launches and requests, at least two tokens, and a positive timeout")
    measure(args)


if __name__=="__main__":
    main()
