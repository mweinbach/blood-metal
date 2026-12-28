#!/usr/bin/env python3
"""Check a Glimmer affine projection candidate against its shipped kernel.

Example using a local mixed checkpoint and a compiled library:

    python bench_projection.py m5-budget-13.96 gate 3 128 --rows 16 \
        --variant blood_fragment3_lanes_stream:128:32:16:1

Measure the complete gate → SwiGLU edge, including separate activation
and the intermediate BF16 traffic in the control. The fused candidate must
match every logical half-width result. This also covers incomplete tiles.

    python bench_projection.py m5-metal-13.5 gate 4 256 --rows 251 --swiglu \\
        --variant blood_swiglu4_32:64:32:32:1

The variant syntax is Metal function:threads:columns:rows:partitions.
Use only functions compiled for the chosen layout, bit depth, and group.
Additional libraries and paths are local. No checkpoint is modified.
"""
import argparse
import contextlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
from mac_pack import index, BASE
from tile_mac import LANES, is_fragment

ROOT=Path(__file__).resolve().parents[2]
SHAPES={
    "gate":("mlp.gate_up_proj",39936,6656),
    "down":("mlp.down_proj",6656,19968),
    "out":("self_attn.o_proj",6656,4096),
    "qkv":("self_attn.qkvg_proj",8704,6656),
    "head":("lm_head",202048,6656),
}


def spec(text):
    parts=text.split(":")
    if len(parts)!=5 or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*",parts[0]):
        raise ValueError("Specify function:threads:columns:rows:partitions")
    threads,cols,height,split=map(int,parts[1:])
    if (threads<32 or threads>256 or threads%32 or cols not in (16,32,64) or
            height not in (16,32,64,96,128) or split not in (1,threads//32)):
        raise ValueError("Bad SIMD group, tile or split")
    return (parts[0],threads,cols,height,split)


def fixtures(path,kind,bits,group,limit):
    manifest=json.loads((path/"blood.json").read_text())
    layout=manifest["layout"]
    stem,n,k=SHAPES[kind]
    if not is_fragment(layout,stem,bits):
        raise ValueError("Pack has no cooperative fragment layout")
    bank=index(path)
    result=[]
    for i in range(1 if kind=="head" else 52):
        prefix=stem if kind=="head" else f"layers.{i}.{stem}"
        w,ab=bank[prefix+".weight"],bank[prefix+".affine"]
        if w.shape!=(n,k*bits//32) or ab.shape!=(n,k//group):
            continue
        if w.dtype!="U32" or ab.dtype!="U32" or w.file!=ab.file:
            raise ValueError("Expected affine pairs beside the codes")
        if result and result[0][0]!=w.file:
            raise ValueError("Select a single checkpoint shard")
        result.append((w.file,w.offset,ab.offset))
    if not result:
        raise ValueError(f"No {kind} projection with Q{bits} g{group} in {path.name}")
    # Sample distinct layers, spread across the checkpoint.
    count=min(len(result),limit)
    chosen=[result[i*len(result)//count]for i in range(count)]
    return k,n,layout,chosen


def validate_swiglu(args,ref,layout,generated):
    """The gate epilogue writes half the logical columns. Check its ABI
    before submitting: the projection probe can also run custom functions.
    """
    active=getattr(args,"swiglu",False)
    variants=[spec for spec in [ref,*args.variant] if spec[0].startswith("blood_swiglu")]
    if active and (generated or args.kind!="gate" or ref in variants):
        raise ValueError("Use --swiglu with real gate weights and a separate projection control")
    if variants and not active:
        raise ValueError("Use --swiglu when testing fused outputs")
    for name,threads,cols,rows,parts in variants:
        if cols!=32 or parts!=1 or rows not in (16,32):
            raise ValueError("SwiGLU uses 16×32 or 32×32 and an unsplit reduction")
        # Enforce the contracts of registered kernels. Locally generated
        # experiments keep their own name and geometry in report metadata.
        live=re.fullmatch(r"blood_swiglu([34])(_lanes)?(_stream)?_(16|32)",name)
        if live:
            lanes=args.bits==3 and layout==LANES
            if int(live[1])!=args.bits or bool(live[2])!=lanes or int(live[4])!=rows:
                raise ValueError("SwiGLU shape, precision or stored layout differs from the checkpoint")
            if live[3] and args.group%64:
                raise ValueError("Streaming four K slices requires a 64-code aligned group")
    return active


def control(bits,layout,rows,n,k,group):
    suffix="_lanes" if bits==3 and layout==LANES else ""
    base=f"blood_fragment{bits}{suffix}"
    if rows>32 or (rows>16 and n==39936 and k==6656 and group>=64):
        if group in (64,128,256) and k%group==0:
            return f"blood_prefill{bits}{suffix}_stream_32",64,32,32,1
        nt=16 if n==8704 else 32
        return f"blood_prefill{bits}{suffix}_{nt}",32 if nt==16 else 128 if n>=16384 else 64,nt,32,1
    if n==39936 and (bits==3 or group==256):
        return base+"_stream",128 if bits==4 else 64,32,16,1
    if n<=8704 and k%128==0:
        parts=8 if k<=4096 else 4
        if k==19968 and group==256 and bits==4:
            return base+"_quad256",128,32,16,4
        return f"{base}_k{parts}",parts*32,32,16,parts
    return base+"_32",64,32,16,1


def describe(path,args,chosen,k,n,layout):
    import hashlib
    h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(schema="blood.projection.v1",model=path.name,
                manifest_sha256=h(path/"blood.json"),shader_sha256=h(args.library),
                kind=args.kind,layout=layout,rows=args.rows,input=k,output=n,
                bits=args.bits,group=args.group,layers=len(chosen),repetitions=args.reps,
                tensor_bytes=n*k*args.bits//8+4*n*(k//args.group))


def parse_results(output,control,variants,expected):
    rows=output.splitlines()
    if len(rows)!=1+len(variants):raise ValueError("Incomplete projection measurements")
    result=[]
    for line,ref in zip(rows,[control,*variants]):
        fields=line.split()
        values=dict(part.split("=",1)for part in fields[1:])
        elapsed=float(values["ns"])
        if (fields[0]!=ref[0] or int(values["threads"])!=ref[1] or
                values["tile"]!=f"{ref[3]}x{ref[2]}" or int(values["parts"])!=ref[4]
                or int(values["matched"])!=expected or not 0<elapsed<float("inf")):
            raise ValueError(f"Invalid projection result for {ref[0]}")
        result.append(dict(kernel=ref[0],threads=ref[1],columns=ref[2],tile_rows=ref[3],
                           splits=ref[4],ns=elapsed,min_ns=float(values["min_ns"]),matched=expected,
                           gb_s=float(values["GB/s"])))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("kind",choices=SHAPES)
    p.add_argument("bits",type=int,choices=(3,4))
    p.add_argument("group",type=int,choices=(64,128,256))
    p.add_argument("--rows",type=int,default=16)
    p.add_argument("--library",type=Path,default=ROOT/".work"/"glimmer.metallib")
    p.add_argument("--bench",type=Path,help="Reuse an already compiled bench_projection.mm")
    p.add_argument("--layers",type=int,default=12)
    p.add_argument("--reps",type=int,default=9)
    p.add_argument("--json",action="store_true",help="Emit machine-readable sample metadata, timings and binding sizes")
    p.add_argument("--swiglu",action="store_true",help="Compare Glimmer gate plus activation against fused blood_swiglu* kernels")
    p.add_argument("--control",type=spec)
    p.add_argument("--variant",type=spec,action="append",default=[])
    args=p.parse_args()
    try:
        report=measure(args)
        if args.json:
            print(json.dumps(report,allow_nan=False))
    except (ValueError,OSError,subprocess.CalledProcessError) as err:
        p.error(str(err))


@contextlib.contextmanager
def compile_probe(existing=None):
    with tempfile.TemporaryDirectory(prefix="blood-fragment-") as d:
        bench=existing or Path(d)/"bench_projection"
        if existing is None:
            subprocess.run(["xcrun","clang++","-O3","-std=c++17","-fobjc-arc","-framework","Foundation",
                            "-framework","Metal",str(Path(__file__).with_suffix(".mm")),"-o",str(bench)],check=True)
        yield bench.resolve()


def measure(args):
    if not (1<=args.rows<=1024 and 1<=args.layers<=32 and 3<=args.reps<=256):
        raise ValueError("Rows must be 1–1024, layers 1–32, repetitions 3–256")
    generated=args.model is None
    if generated:
        if args.kind not in ("gate","down") or args.control or args.variant or not args.json:
            raise ValueError("Generated fixtures are reserved for the latency calibration")
        _,n,k=SHAPES[args.kind]
        if k%args.group or args.bits not in (3,4):
            raise ValueError("Bad projection fixture format")
        layout=LANES
        chosen=[("--fixture",0,0)]*args.layers
    else:
        path=args.model if args.model.exists() else BASE/"models"/args.model
        k,n,layout,chosen=fixtures(path,args.kind,args.bits,args.group,args.layers)
    ref=args.control or control(args.bits,layout,args.rows,n,k,args.group)
    if any(t[1]>256 or k%(t[4]*16) or n%t[2] or t[4]!=ref[4] for t in [ref,*args.variant]):
        raise ValueError("Split is incompatible with this input dimension")
    activate=validate_swiglu(args,ref,layout,generated)
    # A candidate has to produce every bit in the full output, including
    # the last partial row. A split-K control must use the same reduction.
    run=[(k,n,args.rows,args.group,args.bits,len(chosen),args.reps),
         *((x,y)for _,x,y in chosen if not generated),ref,*args.variant]
    text="".join(" ".join(map(str,line))+"\n"for line in run)
    with compile_probe(args.bench) as bench:
        cmd=[str(bench.resolve()),str(args.library),str(chosen[0][0])]
        if activate: cmd.append("--swiglu")
        if generated:
            import hashlib
            info=dict(schema="blood.projection.v1",fixture="generated-v1",kind=args.kind,layout=layout,
                      shader_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
                      rows=args.rows,input=k,output=n,bits=args.bits,group=args.group,
                      layers=len(chosen),repetitions=args.reps)
        else:
            info=describe(path,args,chosen,k,n,layout)
        if args.json:
            buf=subprocess.run(cmd,input=text,text=True,check=True,stdout=subprocess.PIPE)
            records=parse_results(buf.stdout,ref,args.variant,args.rows*(n//2 if activate else n)*len(chosen))
            if activate: info.update(activation="swiglu",result_columns=n//2)
            return dict(info,results=records)
        else:
            print(f"{path.name} {args.kind} Q{args.bits} group {args.group} · "
                  f"{len(chosen)} × {args.rows}×{k}×{n} · {args.reps} rounds",flush=True)
            subprocess.run(cmd,input=text,text=True,check=True)


if __name__=="__main__":
    main()
