#!/usr/bin/env python3
"""Rewrite the physical Q3 weight stream. Quantized values and sizes are invariant.

An existing checkpoint is never edited. Conversion compares every matrix in
the original packing, including every affine word. No GPU or teacher is needed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import os
import shutil
import struct
import tempfile

import numpy as np

from mac_pack import EXTRAS, PAGE, Writer, index
from mix_packs import projection_form
from tile_mac import LANES, MIXED, MIXED_FORMATS, layout_version, zip3_16, unzip3_16


def inspect(source):
    meta = json.loads((source/"blood.json").read_text())
    cfg = json.loads((source/"config.json").read_text())
    payload = source/"model.safetensors"
    layout = meta.get("layout")
    with payload.open("rb") as weights:
        size, = struct.unpack("<Q", weights.read(8))
        if not 2 <= size < min(100_000_001, payload.stat().st_size):
            raise ValueError("Invalid Blood tensor header")
        tags = json.loads(weights.read(size))["__metadata__"]
    if (layout not in MIXED_FORMATS or meta["network"] != "glimmer1.5" or not meta["fused"] or
        cfg["blood_quantization"]["layout"] != layout or meta["file_bytes"] != payload.stat().st_size or
        tags.get("network") != meta["network"] or tags.get("layout") != layout or
        tags.get("blood_version") != layout_version(layout) or tags.get("format") != "blood-metal"):
        raise ValueError("Expected matching fused Q3/Q4 target metadata")
    if list(source.glob("*.safetensors")) != [payload]:
        raise ValueError("Provide a single-file Blood pack")
    inp = index(source)
    names = set()
    for layer in range(52):
        for projection in ("gate_up_proj", "down_proj"):
            key = f"layers.{layer}.mlp.{projection}.weight"
            bits, _, _ = projection_form(key, inp)
            if bits == 3:
                names.add(key)
    # V1 profiles use 3-bit codes exclusively on the MLP projections. Never
    # reinterpret a Q3 projection in another bank as a Q4 plane.
    counts = meta.get("formats", meta.get("adaptive_mlp", {}).get("formats", {}))
    if sum(v["matrices"] for v in counts.values() if v["bits"] == 3) != len(names) or not names:
        raise ValueError("Only Q3 MLP projections in the named mixed-precision schedule are supported")
    return meta, cfg, tags, inp, names


def rearrange(source, destination, *, layout=LANES):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Use a new destination: {destination}")
    meta, cfg, tags, inputs, names = inspect(source)
    if layout not in MIXED_FORMATS or layout == meta["layout"]:
        raise ValueError(f"Expected layout conversion, got {meta['layout']} -> {layout}")
    forward, reverse = (zip3_16, unzip3_16) if layout == LANES else (unzip3_16, zip3_16)
    writer = Writer({**tags, "blood_version":layout_version(layout), "layout":layout})
    for name, tensor in inputs.items():
        writer.add(name, tensor.shape, tensor.dtype)
    if writer.bytes != meta["packed_bytes"]:
        raise ValueError("Weight index and conversion report disagree")
    destination.parent.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(destination.parent).free < writer.bytes + (256 << 20):
        raise OSError("Insufficient capacity for a second copy")
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".blood-q3-lanes-") as tmp:
        temp = Path(tmp)
        payload = temp/"model.safetensors"
        writer.begin(payload)
        with payload.open("r+b", buffering=0) as sink:
            for key, tensor in inputs.items():
                data = tensor.read()
                if key in names:
                    forward_chunk = 1024
                    for i in range(0, data.shape[0], forward_chunk):
                        writer.write(sink, key, forward(data[i:i+forward_chunk]), i*data.strides[0])
                else:
                    writer.write(sink, key, data)
            os.fsync(sink.fileno())
        out = index(temp)
        for key, tensor in inputs.items():
            data = tensor.read()
            check = out[key].read()
            if key in names:
                for i in range(0, data.shape[0], 1024):
                    if not np.array_equal(data[i:i+1024], reverse(check[i:i+1024])):
                        raise ValueError(f"Lane round-trip failed at {key} row {i}")
            elif not np.array_equal(data.view("u1"), check.view("u1")):
                raise ValueError(f"Unrelated data changed at {key}")
        for name in (*EXTRAS, "tokenizer.btk", "precision.json"):
            if (source/name).is_file():
                shutil.copyfile(source/name, temp/name)
        meta.update(layout=layout, file_bytes=payload.stat().st_size, data_offset=writer.offset,
                    page=PAGE, lane_conversion=dict(from_layout=meta["layout"], matrices=len(names),
                    verified=True, input_sha256=hashlib.sha256((source/"blood.json").read_bytes()).hexdigest()))
        cfg["blood_quantization"]["layout"] = layout
        for name, doc in (("blood.json",meta), ("config.json",cfg)):
            (temp/name).write_text(json.dumps(doc, indent=2, allow_nan=False)+"\n")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        temp.rename(destination)
    return meta["lane_conversion"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--legacy", action="store_true", help="restore v1 Q3 strips for an older reader")
    args = p.parse_args()
    try:
        print(json.dumps(rearrange(args.source, args.destination, layout=MIXED if args.legacy else LANES)))
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))
