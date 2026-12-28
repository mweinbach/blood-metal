#!/usr/bin/env python3
"""Materialize a calibrated M5 per-projection recipe. No dequantization step.

Only the two MLP matrices per layer may change. Other tensors come from
candidate zero. Candidate order is recorded by score_mlp.py. Keep the source
snapshots untouched and stream only the slices selected for the new pack.
"""
import argparse
import hashlib
import json
from pathlib import Path
import os
import tempfile
import shutil
import time
import numpy as np

from mac_pack import BASE, EXTRAS, PAGE, Writer, index
from tile_mac import LAYOUT, FRAGMENTS, MIXED_FORMATS, layout_version


def select_matrix(name,plan):
    if not name.startswith("layers.") or ".mlp." not in name:
        return 0
    _,layer,_,projection,field=name.split(".")
    if field not in ("weight","affine") or projection not in ("gate_up_proj","down_proj"):
        raise ValueError(f"Unknown fused MLP entry {name}")
    ix=int(layer)
    if not 0<=ix<len(plan["choices"]):
        raise ValueError(f"Unexpected layer {layer}")
    key="gate" if projection=="gate_up_proj" else "down"
    selected=plan["choices"][ix][key]["candidate"]
    if type(selected)!=int or not 0<=selected<len(plan["candidates"]):
        raise ValueError(f"Unknown MLP format at {layer}")
    return selected


def projection_form(key,table):
    w=table[key]
    sb=table[key.removesuffix(".weight")+".affine"]
    n,width=w.shape
    if ".mlp.gate_up_proj." in key:
        expected,k=39936,6656
    else:
        expected,k=6656,19968
    bits=width*32//k
    group=k//sb.shape[1]
    if (w.dtype!="U32" or sb.dtype!="U32" or n!=expected or width*32!=k*bits or
        bits not in (3,4) or group not in (32,64,128,256) or sb.shape!=(n,k//group)):
        raise ValueError(f"Bad fused MLP projection {key}")
    return bits,group,w.size+sb.size


def selected_layout(manifests, q3_sources):
    """Only Q3 banks depend on the distinction between v1 and v2.

    Q4, Q8, embeddings and all affine pairs are byte compatible. Gate and
    down must agree on their intermediate channel order even when the bit
    widths differ. Channel permutations require a separate allocation run.
    """
    if any(doc.get("layout") not in FRAGMENTS for doc in manifests):
        raise ValueError("Expected Apple fragment checkpoint layouts")
    orders = [doc.get("quantizer", {}).get("order") for doc in manifests]
    if any(order != orders[0] for order in orders):
        raise ValueError("MLP candidates use different intermediate channel order")
    layouts = {manifests[i]["layout"] for i in q3_sources}
    if not layouts:
        return LAYOUT
    if not layouts <= set(MIXED_FORMATS):
        raise ValueError("Three-bit projections require a mixed precision source")
    if len(layouts) != 1:
        raise ValueError("Use repack_lanes.py to normalize the selected Q3 layouts before assembly")
    return layouts.pop()

def materialize(planfile,home,output,verify=False):
    start=time.monotonic()
    if output.exists():
        raise FileExistsError("Choose a new checkpoint destination")
    recipe=planfile.read_bytes()
    spec=json.loads(recipe)
    if spec.get("schema")!="blood.mlp-plan.v1" or len(spec["choices"])!=52:
        raise ValueError("Expected a complete 52-layer allocation")
    packs=spec["candidates"]
    if not packs or any(not x or Path(x).name!=x or x in (".","..") for x in packs):
        raise ValueError("Expected candidate basenames relative to the models directory")
    tables=[]
    manifests=[]
    for name in packs:
        path=home/name
        doc=json.loads((path/"blood.json").read_text())
        if (doc.get("layout") not in FRAGMENTS or doc.get("network")!="glimmer1.5" or not doc.get("fused")
                or doc["revision"]!=spec["revision"] or doc["source"]!=spec["source"]
                or doc["file_bytes"]!=(path/"model.safetensors").stat().st_size):
            raise ValueError(f"Inconsistent metadata or revision for {name}")
        entries=index(path)
        if tables and entries.keys()!=tables[0].keys():
            raise ValueError("Checkpoints must contain the same tensors")
        tables.append(entries)
        manifests.append(doc)
    choices={}
    modes={}
    recipe_cost=0
    q3_sources=set()
    for name in tables[0]:
        ix=select_matrix(name,spec)
        choices[name]=tables[ix][name]
        if ".mlp." in name and name.endswith(".weight"):
            bits,group,size=projection_form(name,tables[ix])
            if bits==3:
                q3_sources.add(ix)
            i=int(name.split(".")[1])
            decision=spec["choices"][i]["gate" if ".gate_up_" in name else "down"]
            if [bits,group,size]!=[decision[k] for k in ("bits","group","bytes")]:
                raise ValueError(f"Unexpected format or payload for {name}")
            rec=modes.setdefault(f"q{bits}_g{group}",dict(bits=bits,group=group,matrices=0,values=0))
            rec["matrices"]+=1
            rec["values"]+=choices[name].size*8//bits
            recipe_cost+=size
    if recipe_cost!=spec["mlp_bytes"]:
        raise ValueError("Unexpected MLP payload size")
    layout=selected_layout(manifests,q3_sources)
    mode="bf16-adaptive"
    writer=Writer(dict(format="blood-metal",blood_version=layout_version(layout),
                       network="glimmer1.5",conversion=mode,layout=layout))
    for name,tensor in choices.items():
        writer.add(name,tensor.shape,tensor.dtype)
    if writer.bytes!=spec["tensor_bytes"] or writer.bytes>int(spec["budget_gb"]*1e9):
        raise ValueError("Model payload violates the selected budget")
    output.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(output.parent).free<writer.bytes+(256<<20):
        raise OSError("Insufficient disk capacity")
    with tempfile.TemporaryDirectory(prefix=".blood-assemble-",dir=output.parent) as folder:
        temp=Path(folder)
        payload=temp/"model.safetensors"
        writer.begin(payload)
        with payload.open("r+b",buffering=0) as f:
            for key,tensor in choices.items():
                data=tensor.read()
                writer.write(f,key,data)
            os.fsync(f.fileno())
        if verify:
            out=index(temp)
            for key,tensor in choices.items():
                if key not in out or not np.array_equal(out[key].read(),tensor.read()):
                    raise ValueError(f"Post-write comparison failed for {key}")
        first=home/packs[0]
        for fn in EXTRAS:
            if (first/fn).is_file():
                shutil.copyfile(first/fn,temp/fn)
        cfg=json.loads((first/"config.json").read_text())
        cfg["blood_quantization"]=dict(layout=layout,group=manifests[0]["group"],fused=True,mode=mode,
                                      mlp_plan="precision.json")
        (temp/"config.json").write_text(json.dumps(cfg,indent=2)+"\n")
        (temp/"precision.json").write_bytes(recipe)
        report={key:manifests[0][key] for key in ("network","source","revision","source_bytes","group","fused","matrices")}
        order=manifests[0].get("quantizer",{}).get("order")
        if order is not None:
            report["quantizer"]=dict(method=mode,order=order)
        orig=report["source_bytes"]
        report.update(conversion=mode,layout=layout,packed_bytes=writer.bytes,file_bytes=payload.stat().st_size,
                      page=PAGE,data_offset=writer.offset,saved_bytes=orig-writer.bytes,saved_pct=100-100*writer.bytes/orig,
                      adaptive_mlp=dict(formats=modes,calibration=spec["calibration_sha256"],values=spec["samples"],
                                        teacher_mse=spec["mean_relative_error"],plan_sha256=hashlib.sha256(recipe).hexdigest(),
                                        verified=bool(verify)),elapsed_s=round(time.monotonic()-start,2))
        (temp/"blood.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        if output.exists():
            raise FileExistsError(output)
        temp.rename(output)
    print(output,writer.bytes,"bytes",json.dumps(modes))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--models",type=Path,default=BASE/"models")
    p.add_argument("--verify",action="store_true",help="Check every stored byte against the assigned input pack")
    args=p.parse_args()
    materialize(args.plan,args.models,args.output,args.verify)


if __name__=="__main__":
    main()
