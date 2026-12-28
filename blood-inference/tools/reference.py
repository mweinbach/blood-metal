"""Independent MLX reference runs. No network, remote Python, or server."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / ".blood-inference"
PROMPT = 'Write a Python function that merges two sorted lists. Include tests.'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE / "models")
    p.add_argument("--output", type=Path, default=BASE / "results")
    p.add_argument("--target", default="target")
    p.add_argument("--draft", default="draft")
    p.add_argument("--blocks", type=int, nargs="+", default=[0, 8])
    p.add_argument("--prompt", default=PROMPT)
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--repeats", type=int, default=1)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for block in args.blocks:
        for r in range(args.repeats):
            dest = args.output / f"mlx-{Path(args.target).name}-b{block}-{r}.log"
            call = [sys.executable, '-m', 'mlx_vlm.generate', '--model', str((args.root / args.target).resolve()),
                    '--temperature', '0', '--reasoning-effort', 'low', '--max-tokens', str(args.tokens),
                    '--prompt', args.prompt]
            if block:
                call.extend(['--draft-model', str((args.root / args.draft).resolve()),
                             '--draft-kind', 'dflash', '--draft-block-size', str(block)])
            print(dest, flush=True)
            env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
            start = time.monotonic()
            with dest.open('w') as out:
                result = subprocess.run(call, env=env, stdout=out, stderr=subprocess.STDOUT)
            print(f"elapsed={time.monotonic()-start:.2f}", dest.read_text()[-1120:], flush=True)
            result.check_returncode()


if __name__ == '__main__':
    main()
