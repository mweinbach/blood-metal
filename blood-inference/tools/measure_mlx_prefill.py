"""Offline MLX-VLM cold-prefix reference using Blood's exact synthetic prompts.

Measures time through the first generated ID after input encoding. The target
is the original MLX pack. Specify the optional assistant to include draft
bookkeeping. There is no KV reuse across calls. A new output file is required.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics as stats
import time

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

from compare_decode import boundary_fixtures

MODELS = Path(__file__).resolve().parents[2] / ".blood-inference" / "models"


def run(model, proc, assistant, inputs, chunk):
    import mlx.core as mx
    from mlx_vlm import stream_generate
    args = dict(max_tokens=1, temperature=0.0, input_ids=inputs)
    if assistant:
        draft, kind = assistant
        args.update(draft_model=draft, draft_kind=kind, draft_block_size=16)
    if chunk:
        args["prefill_step_size"] = chunk
    mx.reset_peak_memory()
    start = time.perf_counter_ns()
    stream = stream_generate(model, proc, "", **args)
    first = None
    for item in stream:
        if item.generation_tokens and first is None:
            first = (time.perf_counter_ns() - start) / 1e6
            token = int(item.token)
    if (first is None or item.generation_tokens != 1 or item.prompt_tokens != inputs.size
            or getattr(item, "cached_tokens", 0)):
        raise RuntimeError("Expected one ID and a completely new prefix of the specified length")
    return dict(first_ms=first, first_id=token, engine_tps=item.prompt_tps,
                peak_gb=mx.get_peak_memory()/1e9)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--target", default=MODELS/"target", type=Path)
    p.add_argument("--draft", type=Path)
    p.add_argument("--step", type=int, help="Leave unset for the installed MLX-VLM default")
    p.add_argument("--sizes", type=int, nargs="+", default=[128,512,1024,2048,4096,8192])
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if not 1 <= args.repeats <= 999 or args.step is not None and args.step <= 0:
        p.error("Expected a positive step and 1..999 measured repeats")
    if any(not n.is_dir() for n in [args.target, *([args.draft] if args.draft else [])]):
        p.error("Use a local folder for each model")
    fixtures = list(boundary_fixtures(args.sizes))
    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.speculative.drafters import load_drafter, validate_drafter_compatibility
    model, proc = load(str(args.target.resolve()), trust_remote_code=False)
    tokenizer = getattr(proc, "tokenizer", proc)
    assistant = None
    if args.draft:
        assistant = load_drafter(str(args.draft.resolve()), kind="dflash", trust_remote_code=False)
        validate_drafter_compatibility(model, *assistant)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        for label, prompt in fixtures:
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            if len(ids) != int(label[4:]):
                raise ValueError(f"Unexpected tokenization at {label}")
            inputs = mx.array([ids], dtype=mx.uint32)
            mx.eval(inputs)
            runs = [run(model, proc, assistant, inputs, args.step) for _ in range(args.repeats+1)]
            if len({s["first_id"] for s in runs}) != 1:
                raise RuntimeError(f"First ID changed during {label}")
            first = stats.median(s["first_ms"] for s in runs[1:])
            row = dict(schema="mlx-vlm.prefill.v1", device=mx.device_info()["device_name"],
                       os=platform.mac_ver()[0], version=importlib.metadata.version("mlx-vlm"),
                       model=args.target.name, draft=args.draft.name if args.draft else "",
                       step=args.step, case=label, prompt=len(ids), ids=[runs[0]["first_id"]],
                       prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                       wall_tps=len(ids)*1000/first, first_ms=first, runs=runs)
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(f"{label}   {row['wall_tps']:.1f} tok/s   {first:.1f} ms   ID {row['ids'][0]}", flush=True)


if __name__ == "__main__":
    main()
