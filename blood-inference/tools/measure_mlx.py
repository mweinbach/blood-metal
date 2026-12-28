"""Out-of-process accuracy and speed reference for the Blood engine."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

import mlx.core as mx
from mlx_vlm import load, stream_generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.speculative.drafters import load_drafter, validate_drafter_compatibility

BASE = Path(__file__).resolve().parents[2] / ".blood-inference"
PROMPTS = {
    "code": "Write a Python function that merges two sorted lists. Include tests.",
    "json": "Return a JSON array of 20 objects, each with keys id, name and count. Consecutive ids starting at 1. No markdown.",
    "prose": "Explain why a lighthouse looks lower near the horizon in clear language. Give two everyday comparisons.",
    "math": "Sum the first 50 positive square numbers and show two different ways of proving the result.",
    "short": "What is the capital of Italy? Reply in one word.",
}


def benchmark(model, processor, drafter, kind, prompt, limit, block):
    params = dict(max_tokens=limit, temperature=0.0)
    if block:
        params.update(draft_model=drafter, draft_kind=kind, draft_block_size=block)
    mx.reset_peak_memory()
    first = None
    ids = []
    started = time.perf_counter_ns()
    last_ns = started
    times = []
    for item in stream_generate(model, processor, prompt, **params):
        now = time.perf_counter_ns()
        if item.is_draft:
            continue
        # Final detokenizer flush can repeat the previous token. Use the
        # cumulative generation index so real repeated IDs still count.
        if item.token is not None and item.generation_tokens > len(ids):
            if item.generation_tokens != len(ids) + 1:
                raise RuntimeError("Noncontiguous generation index")
            ids.append(int(item.token))
            if first is None:
                first = now
            times.append((len(ids), now - started))
            last_ns = now
    if item.token_ids is not None and ids != item.token_ids:
        raise RuntimeError("Stream IDs differ from final token summary")
    if len(ids) > limit:
        raise RuntimeError("Decoder exceeded the token budget")
    if first is None or len(ids) < 2:
        raise RuntimeError("No measurable decode")
    acceptance = list(getattr(drafter, "accept_lens", [])) if block else []
    attempts = list(getattr(drafter, "draft_lens", [])) if block else []
    return dict(
        backend="mlx-vlm", device=mx.device_info()["device_name"],
        os=platform.mac_ver()[0], block=block, prompt_tokens=item.prompt_tokens,
        tokens=len(ids), ttft_ms=(first-started)/1e6,
        decode_tps=(len(ids)-1)*1e9/(last_ns-first),
        total_tps=len(ids)*1e9/(last_ns-started), peak_bytes=mx.get_peak_memory(),
        model_prompt_tps=item.prompt_tps, model_generation_tps=item.generation_tps,
        accepted=acceptance, drafted=attempts, token_ids=ids,
        elapsed_ns=times, prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),
        id_hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE / "models")
    p.add_argument("--output", type=Path, default=BASE / "results" / "reference.jsonl")
    p.add_argument("--target", default="target")
    p.add_argument("--draft", default="draft")
    p.add_argument("--blocks", type=int, nargs="+", default=[0, 4, 8, 16])
    p.add_argument("--cases", nargs="+", default=["code", "json", "prose", "math"], choices=list(PROMPTS))
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--warmup", type=int, default=32)
    args = p.parse_args()
    start = time.monotonic()
    target = (args.root / args.target).resolve()
    model, proc = load(str(target), trust_remote_code=False)
    draft = kind = None
    if any(args.blocks):
        draft, kind = load_drafter(str((args.root / args.draft).resolve()), kind="dflash", trust_remote_code=False)
        validate_drafter_compatibility(model, draft, kind)
    print(f"Loaded in {time.monotonic()-start:.2f}s", flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    prompts = {key: apply_chat_template(proc, model.config, PROMPTS[key], num_images=0,
                                        reasoning_effort="low", current_date="2026-12-27") for key in args.cases}
    # Warm each block shape so compile time and page faults do not inflate one mode.
    for b in args.blocks:
        if args.warmup:
            benchmark(model, proc, draft, kind, prompts[args.cases[0]], args.warmup, b)
    with args.output.open("w") as f:
        for r in range(args.repeats):
            for key, text in prompts.items():
                for b in (args.blocks if r % 2 == 0 else args.blocks[::-1]):
                    result = benchmark(model, proc, draft, kind, text, args.tokens, b)
                    result.update(case=key, repeat=r, target=args.target, draft=args.draft if b else None)
                    print(json.dumps(result, separators=(",", ":")), file=f, flush=True)
                    print(key, r, b, result["tokens"], round(result["decode_tps"],2),
                          round(result["ttft_ms"], 2), result["id_hash"][:12], flush=True)


if __name__ == "__main__":
    main()
