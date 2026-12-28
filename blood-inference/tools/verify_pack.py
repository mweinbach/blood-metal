#!/usr/bin/env python3
"""Audit a Blood affine repack, byte for byte, without materializing the model."""
import argparse
import json
from pathlib import Path
import numpy as np
from tile_mac import is_fragment, unpack16, unscale16, ROW_MAJOR
from mac_pack import PAGE, index, plan


def verify(src, dest):
    report = json.loads((dest/"blood.json").read_text())
    if report["conversion"] != "repack":
        raise ValueError("A post-training quantization needs numerical evaluation")
    group = int(report["group"])
    sources = index(src)
    packed = index(dest)
    writer, work = plan(sources, report['network']=="dflash2", "repack", group, report['fused'])
    if set(writer.header) - {'__metadata__'} != set(packed):
        raise ValueError("Tensor set mismatch")
    for key, t in packed.items():
        entry = writer.header[key]
        lo, hi = entry['data_offsets']
        if (tuple(entry['shape']) != t.shape or entry['dtype'] != t.dtype or
                t.offset != report['data_offset'] + lo or t.offset % 16 or t.size != hi-lo):
            raise ValueError(f"Invalid layout for {key}")
    if report['data_offset'] % PAGE or writer.bytes != report['packed_bytes']:
        raise ValueError("Invalid data alignment or payload size")
    checked = 0
    for out, names, bits, g in work:
        dst = packed[out].read()
        if bits:
            table = packed[out.removesuffix(".weight")+".affine"].read()
        tiled = is_fragment(report.get("layout",ROW_MAJOR),out,bits)
        start = 0
        for key in names:
            orig = sources[key].read()
            for i in range(0,len(orig),4096):
                rows = slice(start+i, start+min(i+4096,len(orig)))
                codes = unpack16(dst[rows]) if tiled else dst[rows]
                if not np.array_equal(orig[i:i+4096],codes):
                    raise ValueError(f"Code changed for {key} at row {i}")
                checked += codes.nbytes
                if bits:
                    sb=unscale16(table[rows]) if tiled else table[rows]
                    view=sb.view('<u2').reshape(len(codes),-1,2)
                    for j,ext in enumerate(('.scales','.biases')):
                        value=sources[key.removesuffix(".weight")+ext].read()[i:i+4096]
                        if not np.array_equal(np.repeat(view[:,:,j],g//64,axis=1),value):
                            raise ValueError(f"Affine data changed for {key}{ext} at row {i}")
                        checked+=value.nbytes
            start += len(orig)
    if checked != report['source_bytes'] or checked != sum(t.size for t in sources.values()):
        raise ValueError("Byte count mismatch")
    print(json.dumps(dict(network=report['network'], tensors=len(sources), verified_bytes=checked,
                          packed_bytes=writer.bytes, saved_bytes=checked-writer.bytes, exact=True)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("packed", type=Path)
    args = p.parse_args()
    verify(args.source, args.packed)
