#!/usr/bin/env python3
"""Fetch only Glimmer checkpoint data. Pin each snapshot and verify all blobs."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from urllib.parse import quote

BASE = "Muse-Glimmer-1.5-30B"
MODELS = {
    "source": "meta-models/" + BASE,
    "source-draft": "meta-models/" + BASE + "-assistant",
    "target": "seudonym/" + BASE + "-QAD-INT4-MLX-4bit",
    "draft": "seudonym/" + BASE + "-QAT-INT4-DFlash2-MLX-4bit",
}
ROOT = Path(__file__).resolve().parents[2] / ".blood-inference" / "models"
ALLOWED = {"README.md", "LICENSE", "USAGE_POLICY.md", "tokenizer.json", "tokenizer_config.json",
           "config.json", "generation_config.json", "chat_template.jinja", "model.safetensors.index.json",
           "processor_config.json", "SHA256SUMS"}


def want(name):
    return name in ALLOWED or re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", name) is not None


def fetch(url, output, resume=False):
    flags = ["--fail", "--silent", "--show-error", "--location", "--retry", "5",
             "--connect-timeout", "20", "--speed-time", "90", "--speed-limit", "128",
             "--proto", "=https", "--proto-redir", "=https", "--output", str(output)]
    if resume:
        flags.extend(["--continue-at", "-"])
    subprocess.run(["curl", *flags, url], check=True)


def digest(path, entry):
    lfs = entry.get("lfs")
    if lfs:
        alg = hashlib.sha256()
        wanted = lfs["sha256"]
    else:
        alg = hashlib.sha1(f"blob {entry['size']}\0".encode())
        wanted = entry["blobId"]
    with path.open("rb") as f:
        for data in iter(lambda: f.read(8 * 1024 * 1024), b""):
            alg.update(data)
    if alg.hexdigest() != wanted:
        raise ValueError(f"checksum mismatch for {path}")


def snapshot(repo, directory, revision, jobs, config_only):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "snapshot.json"
    if manifest.exists():
        data = json.loads(manifest.read_text())
    else:
        tmp = manifest.with_suffix(".tmp")
        fetch(f"https://huggingface.co/api/models/{repo}?blobs=true", tmp)
        data = json.loads(tmp.read_text())
        if data.get("gated") or data["id"] != repo or not re.fullmatch("[a-f0-9]{40}", data["sha"]):
            raise ValueError(f"unavailable or unexpected model {repo}")
        tmp.replace(manifest)
    if data["id"] != repo or (revision and revision != data["sha"]):
        raise ValueError(f"snapshot conflict at {manifest}, choose another directory")
    files = [e for e in data["siblings"] if want(e["rfilename"]) and
             not (config_only and e["rfilename"].endswith(".safetensors"))]
    if not any(e["rfilename"] == "config.json" for e in files):
        raise ValueError(f"{repo} has no configuration")
    required = sum(e["size"] for e in files if not (directory / e["rfilename"]).exists())
    if required > shutil.disk_usage(directory).free:
        raise OSError("Insufficient space for checkpoint")
    print(repo, data["sha"], f"{required / 1e9:.2f} GB to download", flush=True)

    def download(e):
        name = e["rfilename"]
        path = directory / name
        if path.is_file():
            if path.stat().st_size != e["size"]:
                raise ValueError(f"unexpected size: {path}")
            digest(path, e)
        else:
            tmp = path.with_suffix(path.suffix + ".partial")
            start = time.monotonic()
            if not tmp.exists() or tmp.stat().st_size < e["size"]:
                fetch(f"https://huggingface.co/{repo}/resolve/{data['sha']}/{quote(name)}", tmp, tmp.exists())
            if tmp.stat().st_size != e["size"]:
                raise ValueError(f"unexpected download size: {tmp}")
            digest(tmp, e)
            tmp.replace(path)
            print(f"{path.name} verified, {e['size']/1e6:.1f} MB, {time.monotonic()-start:.1f} s", flush=True)

    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        list(pool.map(download, sorted(files, key=lambda f: f["size"])))
    print("Verified", directory, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=list(MODELS))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=3)
    p.add_argument("--config-only", action="store_true")
    p.add_argument("--revision", help="require an exact revision of a single model")
    args = p.parse_args()
    if args.revision and len(args.models) != 1:
        p.error("--revision requires exactly one model")
    for name in args.models:
        snapshot(MODELS[name], args.root / name, args.revision, args.jobs, args.config_only)


if __name__ == "__main__":
    main()
