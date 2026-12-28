#!/usr/bin/env python3
"""Build page-aligned text checkpoints for Blood's Apple GPU decoder.

The repack path keeps every 4-bit code, BF16 scale and BF16 offset. The
calibrated path starts from BF16 instead. Both write normal safetensors,
with combined projections and adjacent BF16 affine coefficients.
"""
import argparse
from collections import OrderedDict
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time

import numpy as np
from tile_mac import ROW_MAJOR, LAYOUT, MIXED, LANES, FRAGMENTS, layout_version, is_fragment, pack_pairs

PAGE = 16384
DTYPES = {"BF16": "<u2", "F16": "<f2", "U32": "<u4", "F32": "<f4"}
BASE = Path(__file__).resolve().parents[2] / ".blood-inference"
EXTRAS = ("LICENSE", "USAGE_POLICY.md", "USAGE_POLICY.txt", "tokenizer.json",
          "tokenizer_config.json", "generation_config.json", "chat_template.jinja")


def canonical(key):
    for prefix in ("model.language_model.", "language_model.model."):
        if key.startswith(prefix):
            key = key[len(prefix):]
            break
    if key in ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"):
        key += ".weight"
    return key


@dataclass(frozen=True)
class Tensor:
    file: Path
    offset: int
    shape: tuple
    dtype: str

    @property
    def size(self):
        return math.prod(self.shape) * np.dtype(DTYPES[self.dtype]).itemsize

    def read(self):
        return np.memmap(self.file, dtype=DTYPES[self.dtype], mode="r", offset=self.offset, shape=self.shape)


def index(directory):
    result = {}
    for path in sorted(directory.glob("*.safetensors")):
        with path.open('rb') as f:
            n, = struct.unpack("<Q", f.read(8))
            if not 2 <= n < min(path.stat().st_size, 100_000_001):
                raise ValueError(f"Invalid tensor header in {path}")
            header = json.loads(f.read(n))
        for name, info in header.items():
            if name == "__metadata__" or "vision" in name or "projector" in name:
                continue
            key = canonical(name)
            if key in result:
                raise ValueError(f"Duplicate {key}")
            lo, hi = info["data_offsets"]
            t = Tensor(path, 8+n+lo, tuple(info["shape"]), info["dtype"])
            if len(t.shape) > 4 or any(int(d) <= 0 for d in t.shape) or lo < 0 or hi-lo != t.size or 8+n+hi > path.stat().st_size:
                raise ValueError(f"Invalid tensor size or bounds for {key}")
            result[key] = t
    return result


def compact_affine(scales, biases, group, original=64):
    """Return interleaved [BF16 scale, BF16 offset] pairs, checking every bit."""
    if scales.shape != biases.shape or scales.dtype != np.uint16 or biases.dtype != np.uint16:
        raise ValueError("Expected matching BF16 scales and biases")
    if group % original or group < original or scales.shape[-1] % (group // original):
        raise ValueError(f"Incompatible group {group} for {scales.shape}")
    r = group // original
    sb = np.empty((scales.shape[0], scales.shape[1]//r, 2), dtype="<u2")
    for i, arr in enumerate((scales, biases)):
        base = arr[:, ::r]
        for j in range(1, r):
            if not np.array_equal(arr[:, j::r], base):
                raise ValueError(f"Affine parameters differ in a group of {group}. Choose a smaller group.")
        sb[:, :, i] = base
    return sb.view("<u4").reshape(sb.shape[:2])


def projections(name, tensors, draft, fuse):
    """Return output name and source row order. No tensor is duplicated."""
    if not fuse:
        return name, [name]
    for path, result, members in (
        ("self_attn", "qkvg", ("q", "k", "v", "gate")),
        ("mlp", "gate_up", ("gate", "up")),
    ):
        if path == "self_attn" and draft:
            members = members[:3]
            result = "qkv"
        for i, part in enumerate(members):
            suffix = f".{path}.{part}_proj.weight"
            if not name.endswith(suffix):
                continue
            if i:
                return None, []
            base = name[:-len(suffix)] + f".{path}."
            names = [f"{base}{k}_proj.weight" for k in members]
            for key in names:
                if key not in tensors:
                    raise ValueError(f"Missing projection {key}")
            return base + result + "_proj.weight", names
    return name, [name]


class Writer:
    """Plan the entire header before streaming the payload in row chunks."""

    def __init__(self, meta):
        self.bytes = 0
        self.header = OrderedDict(__metadata__=meta)
        self.offset = 0

    def add(self, key, shape, dtype):
        if key in self.header:
            raise ValueError(f"Duplicate output tensor {key}")
        if self.bytes % 16:
            raise ValueError(f"{key} offset incompatible with vector loads")
        size = math.prod(shape) * np.dtype(DTYPES[dtype]).itemsize
        self.header[key] = dict(dtype=dtype, shape=shape, data_offsets=[self.bytes, self.bytes+size])
        self.bytes += size

    def begin(self, path):
        hdr = json.dumps(self.header, separators=(",", ":"), allow_nan=False).encode()
        self.offset = ((len(hdr)+8+PAGE-1)//PAGE) * PAGE
        with path.open("xb") as f:
            f.write(struct.pack("<Q", self.offset-8))
            f.write(hdr.ljust(self.offset-8))
            f.truncate(self.offset + self.bytes)

    def write(self, f, name, data, offset=0):
        s = self.header[name]
        lo, hi = s["data_offsets"]
        if offset < 0 or data.nbytes + offset > hi-lo or data.dtype != np.dtype(DTYPES[s["dtype"]]):
            raise ValueError(f"Data violates the plan for {name}")
        f.seek(self.offset + lo + offset)
        data = np.ascontiguousarray(data)
        if f.write(memoryview(data).cast('B')) != data.nbytes:
            raise OSError(f"Short write for {name}")


def plan(tensors, draft, mode, group, fuse, profile=None):
    writer = Writer({"format": "blood-metal", "blood_version": "1",
                     "network": "dflash2" if draft else "glimmer1.5", "conversion": mode})
    work = []
    consumed = set()
    for key in sorted(tensors):
        if key.endswith((".scales", ".biases")):
            continue
        out, parts = projections(key, tensors, draft, fuse)
        if not parts:
            continue
        t = tensors[key]
        consumed.update(parts)
        if len(t.shape) != 2 or "candidate_selector" in key or ".kernel_projection." in key:
            if len(parts) != 1 or t.dtype != "BF16":
                raise ValueError(f"Expected unquantized BF16 for {key}")
            writer.add(out, t.shape, "BF16")
            work.append((out, parts, 0, 0))
            continue
        bits, g = profile(out) if profile else (4, group)
        if any(tensors[k].shape[1:] != t.shape[1:] or tensors[k].dtype != t.dtype for k in parts):
            raise ValueError(f"Incompatible parts in {out}")
        n = sum(tensors[k].shape[0] for k in parts)
        m = t.shape[1]
        if mode == 'repack':
            if t.dtype != "U32" or bits != 4:
                raise ValueError(f"Expected MLX U32 packed Q4 for {key}")
            m *= 8
            for k in parts:
                for suffix in (".scales", ".biases"):
                    meta = k.removesuffix(".weight") + suffix
                    consumed.add(meta)
                    a = tensors[meta]
                    if a.shape != (tensors[k].shape[0], m//64) or a.dtype != "BF16":
                        raise ValueError(f"Bad group metadata for {key}")
        elif t.dtype != "BF16":
            raise ValueError(f"Expected original BF16 for {key}")
        if bits not in (3, 4, 8) or g not in (32, 64, 128, 256) or m % g:
            raise ValueError(f"Incompatible packing for {out}")
        writer.add(out, (n, m * bits//32), "U32")
        writer.add(out.removesuffix(".weight") + ".affine", (n, m//g), "U32")
        work.append((out, parts, bits, g))
    if set(tensors) != consumed:
        raise ValueError(f"Unexpected weights {sorted(set(tensors)-consumed)[:10]}")
    return writer, work


def run(source, output, mode, group, fuse=True, quantizer=None, profile=None, layout=ROW_MAJOR):
    start = time.monotonic()
    if output.exists():
        raise FileExistsError(f"Choose a new output path. Already exists: {output}")
    cfg = json.loads((source/"config.json").read_text())
    draft = "dflash_config" in cfg
    model = cfg.get('text_config', cfg)
    if (model["hidden_size"], model["num_hidden_layers"]) != (6656, 5 if draft else 52):
        raise ValueError("This packing profile is specific to Muse Glimmer 1.5 30B and DFlash-2")
    ts = index(source)
    writer, work = plan(ts, draft, mode, group, fuse, profile)
    writer.header["__metadata__"]["layout"] = layout
    for key, _, bits, _ in work:
        if bits:
            is_fragment(layout,key,bits)
    if layout in FRAGMENTS:
        writer.header["__metadata__"]["blood_version"] = layout_version(layout)
    print(f"Converting {len(ts)} tensors to {len(writer.header)-1}, {writer.bytes/1e9:.3f} GB", flush=True)
    before = sum(t.size for t in ts.values())
    output.parent.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(output.parent).free < writer.bytes + (512 << 20):
        raise OSError("Insufficient free space to finish the checkpoint")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".blood-pack-") as staging:
        path = Path(staging)
        payload = path/"model.safetensors"
        writer.begin(payload)
        with payload.open("r+b", buffering=0) as f:
            for i, (out, parts, bits, g) in enumerate(work):
                wb = ab = 0
                affine = out.removesuffix(".weight") + ".affine"
                for key in parts:
                    arr = ts[key].read()
                    if not bits:
                        writer.write(f, out, arr)
                        wb += arr.nbytes
                        continue
                    if mode == "repack":
                        root = key.removesuffix(".weight")
                        sb = compact_affine(ts[root+".scales"].read(), ts[root+".biases"].read(), g)
                        pairs = ((arr,sb),)
                    else:
                        if quantizer is None:
                            raise TypeError("BF16 packing requires a quantizer")
                        pairs = quantizer(key,arr,bits,g)
                    tiled = is_fragment(layout,out,bits)
                    for w0, sb0 in pairs:
                        for codes, sb in pack_pairs(w0,sb0,tiled,bits=bits,lanes=bits == 3 and layout == LANES):
                            writer.write(f, out, codes, wb)
                            writer.write(f, affine, sb, ab)
                            wb += codes.nbytes
                            ab += sb.nbytes
                for name, size in [(out, wb)] + ([(affine, ab)] if bits else []):
                    lo, hi = writer.header[name]['data_offsets']
                    if hi-lo != size:
                        raise ValueError(f"Incomplete conversion: {name}")
                if i % 32 == 0:
                    print(f"{i+1}/{len(work)} {out} {time.monotonic()-start:.2f}s", flush=True)
            os.fsync(f.fileno())
        for file in EXTRAS:
            if (source/file).is_file():
                shutil.copyfile(source/file, path/file)
        # Keep the upstream architecture and tokenizer files. Distinguish this
        # interleaved representation from MLX's separate plane checkpoint.
        cfg.pop("quantization", None)
        cfg.pop("quantization_config", None)
        cfg["blood_quantization"] = dict(layout=layout, group=group, fused=fuse, mode=mode)
        (path/"config.json").write_text(json.dumps(cfg, indent=2)+"\n")
        source_info = json.loads((source/"snapshot.json").read_text()) if (source/"snapshot.json").is_file() else {}
        formats={}
        for key, _, bits, g in work:
            if not bits:
                continue
            entry=formats.setdefault(f"q{bits}_g{g}",dict(bits=bits,group=g,matrices=0,values=0))
            entry["matrices"]+=1
            nr,nw=writer.header[key]["shape"]
            entry["values"]+=nr*nw*32//bits
        report = dict(network=writer.header["__metadata__"]["network"], conversion=mode,formats=formats,
                      source=source_info.get('id', source.name), revision=source_info.get("sha"),
                      source_bytes=before, packed_bytes=writer.bytes, file_bytes=payload.stat().st_size,
                      saved_bytes=before-writer.bytes, saved_pct=round(100*(1-writer.bytes/before),4),
                      matrices=sum(bool(x[2]) for x in work), page=PAGE, data_offset=writer.offset,
                      layout=layout, group=group, fused=fuse, elapsed_s=round(time.monotonic()-start,3))
        if quantizer and hasattr(quantizer, "report"):
            report["quantizer"] = quantizer.report()
        (path/"blood.json").write_text(json.dumps(report, indent=2)+"\n")
        if output.exists():
            raise FileExistsError(output)
        path.rename(output)
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--group", type=int, choices=(64, 128, 256), default=256)
    parser.add_argument("--unfused", action="store_true")
    parser.add_argument("--metal16", action="store_true", help="Pack 4-bit projections for M5 Metal 4 fragments")
    args = parser.parse_args()
    run(args.source, args.output, "repack", args.group, not args.unfused, layout=LAYOUT if args.metal16 else ROW_MAJOR)


if __name__ == "__main__":
    main()
