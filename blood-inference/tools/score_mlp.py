#!/usr/bin/env python3
"""Fit a byte-budgeted mixed M5 pack from local, already fitted matrices.

Use only the calibration prompts. Score *pairs* of gate/up and down formats
on the same BF16 teacher activations. This captures the nonlinear interaction
of SwiGLU and the error remaining after the final feed-forward RMS operation.
Minimize the sum of squared relative errors using a multiple-choice knapsack.
This is a compression proxy. Use quality.py on an independent suite afterwards.
"""
import argparse
import gc
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from mac_pack import BASE, index
from tile_mac import LAYOUT, FRAGMENTS, unpack_codes, unscale16


def pareto(choices):
    """Keep the best score for each cost, then remove dominated solutions."""
    low=math.inf
    out={}
    for size,(score,route) in sorted(choices.items()):
        if score<low:
            out[size]=(score,route)
            low=score
    return out


def allocate(layers,budget):
    frontier={0:(0.,[])}
    for choices in layers:
        least={}
        for option in choices:
            if option["bytes"]<=0 or not math.isfinite(option["error"]) or option["error"]<0:
                raise ValueError("Invalid candidate cost or score")
            for b,(e,path) in frontier.items():
                size,loss=b+option["bytes"],e+option["error"]
                if size<=budget and (size not in least or loss<least[size][0]):
                    least[size]=(loss,path+[option])
        frontier=pareto(least)
        if not frontier:
            raise ValueError("Model cannot fit this budget with the available formats")
    size=max(frontier)
    loss,route=frontier[size]
    return dict(mlp_bytes=size,mean_relative_error=loss/len(layers),choices=route)


M5_LOSSES = Path(__file__).with_name("m5_losses.json")


def mac_cost(code,channels):
    from m5_profiles import FIT
    fit = FIT[code]
    if channels % fit.group or channels * fit.bits % 8:
        raise ValueError("Format does not divide projection width")
    return channels * fit.bits // 8 + channels // fit.group * 4


def save_losses(path, table):
    """Keep each layer on one line for a reviewable conversion table."""
    data={k:v for k,v in table.items() if k!="errors"}
    with path.open("x") as f:
        f.write("{\n")
        for key,value in data.items():
            f.write(f'  "{key}": '+json.dumps(value,allow_nan=False)+',\n')
        rows=(json.dumps(row,allow_nan=False) for row in table["errors"])
        f.write('  "errors": [\n    '+',\n    '.join(rows)+'\n  ]\n}\n')


def fit_codes(info, samples):
    """Map verified projection recipes to the exact converter settings.

    Same bit width and affine group alone do not define a fit. A change in
    covariance, correction passes, or BF16 rounding can change every code.
    Other experiments are still scoreable, but cannot provide these routes.
    """
    from m5_profiles import ARCH, FIT, text_tensors
    if type(samples) is not int or samples<1 or not isinstance(info,dict):
        raise ValueError("Missing calibration sample count")
    q=info.get("quantizer",{})
    if "fits" in q and q.get("method")!="blood.m5.calibrated.v1":
        raise ValueError("Unknown M5 projection fitter")
    if "order" in q:
        raise ValueError("The converter cannot replay a permuted channel basis")
    assigned={}
    fits=q.get("fits",{"uniform":q})
    for group in fits.values():
        ref=group.get("refinement",{})
        if (group.get("round_weights") is not True or group.get("trials")!=8 or
                group.get("iterations")!=5 or group.get("damp")!=.02 or
                ref.get("method")!="greedy-quadratic-v2" or
                ref.get("samples")!=samples or group.get("samples")!=samples or
                not re.fullmatch("[a-f0-9]{64}",str(ref.get("index_sha256","")))):
            raise ValueError("Candidate uses an unrecognized M5 refinement or calibration")
        for name,meta in group["matrices"].items():
            if name in assigned:
                raise ValueError(f"Repeated candidate projection {name}")
            assigned[name]=next((code for code,fit in FIT.items() if
                    (fit.bits,fit.group,fit.covariance,fit.mix,fit.moves,fit.pair_steps)==
                    (meta.get("bits"),meta.get("group"),ref.get("block"),ref.get("mix"),
                     ref.get("limit"),ref.get("pair_steps"))),None)
    full={k for k,(_,dims) in text_tensors().items() if len(dims)==2}
    if set(assigned)!=full:
        raise ValueError("Incomplete M5 fit manifest")
    fixed={v for name,v in assigned.items() if ".mlp." not in name}
    base=fixed.pop() if len(fixed)==1 else None
    gate=down=""
    for layer in range(ARCH[0]):
        key=f"layers.{layer}.mlp."
        a,b,c=(assigned[key+suffix+"_proj.weight"] for suffix in ("gate","up","down"))
        if a is None or a!=b or c is None:
            raise ValueError(f"Missing or incompatible M5 recipe at layer {layer}")
        gate+=a
        down+=c
    return dict(base=base,gate=gate,down=down)


def projection_proof(manifests, samples):
    """A compact public route map. Private names and fit statistics stay local."""
    records=[]
    for doc in manifests:
        try:
            records.append(fit_codes(doc,samples))
        except (TypeError,KeyError,ValueError,AttributeError):
            # Allow exploratory packs to be measured and spliced by mix_packs.
            # Export will fail if one of their projection scores is requested.
            records.append(None)
    return records


def check_provenance(row, n):
    if (not isinstance(row,dict) or not isinstance(row.get("source"),str) or not row["source"] or
            not isinstance(row.get("revision"),str) or not row["revision"] or
            type(row.get("samples")) is not int or row["samples"]<=0 or
            not isinstance(row.get("calibration_sha256"),str) or
            not re.fullmatch("[a-f0-9]{64}",row["calibration_sha256"]) or
            not isinstance(row.get("layers"),list) or len(row["layers"])!=n):
        raise ValueError("Missing score table, revision or teacher activation provenance")

def export_losses(scores):
    """Publish numerical calibration scores only, excluding file names and activations."""
    from m5_profiles import ARCH, FIT, fixed_payload
    check_provenance(scores,ARCH[0])
    if type(scores.get("fixed_bytes")) is not int:
        raise ValueError("Provide the exact fixed tensor payload")
    recipes=scores.get("recipes")
    if (not isinstance(recipes,list) or not recipes or not isinstance(recipes[0],dict)
            or len(recipes)!=len(scores.get("candidates",[]))):
        raise ValueError("Missing candidate fit records. Re-run scoring with --fit before publishing.")
    fixed = [k for k in "abd" if fixed_payload(k) == scores["fixed_bytes"]]
    if (scores.get("schema") != "blood.mlp-scores.v1" or len(fixed) != 1 or
            recipes[0].get("base")!=fixed[0]):
        raise ValueError("Expected a complete score_mlp table from the M5 recipes")
    codes = {(v.bits, v.group):k for k,v in FIT.items()}
    columns = None
    losses = []
    size = ARCH[1]*ARCH[2]
    for i, layer in enumerate(scores["layers"]):
        values = {}
        for entry in layer:
            a, b = entry["gate"], entry["down"]
            left, right = (codes.get((part["bits"],part["group"])) for part in (a,b))
            if left is None or right is None:
                raise ValueError(f"No matching calibration for layer {i}")
            for side,part,code in (("gate",a,left),("down",b,right)):
                source=part.get("candidate")
                if type(source) is not int or not 0<=source<len(recipes) or not isinstance(recipes[source],dict):
                    raise ValueError(f"Missing fit record at layer {i}")
                route=recipes[source].get(side)
                if not isinstance(route,str) or len(route)!=ARCH[0] or route[i]!=code:
                    raise ValueError(f"Quantizer settings differ from M5 recipe at layer {i}")
            key = left+right
            loss = entry["error"]
            if (key in values or not math.isfinite(loss) or loss<0 or
                    a["bytes"]!=mac_cost(left,2*size) or b["bytes"]!=mac_cost(right,size)
                    or entry["bytes"]!=a["bytes"]+b["bytes"]):
                raise ValueError(f"Invalid or duplicate precision candidate at layer {i}")
            values[key]=loss
        if columns is None:
            columns=sorted(values)
        if not columns or sorted(values)!=columns:
            raise ValueError(f"Inconsistent fit grid at layer {i}")
        losses.append([values[key] for key in columns])
    used=sorted(set(fixed[0]+"".join(columns)))
    from dataclasses import asdict
    return dict(schema="blood.m5.loss.v1",source=scores["source"],revision=scores["revision"],
                samples=scores["samples"],calibration_sha256=scores["calibration_sha256"],
                fixed=fixed[0],shape=list(ARCH),fits={k:asdict(FIT[k]) for k in used},
                columns=columns,errors=losses)


def precision_grid(budget_gb,path=None):
    """Validate the loss table and enumerate all supported MLP allocations."""
    from dataclasses import asdict
    from m5_profiles import ARCH, FIT, fixed_payload
    table = json.loads(Path(path or M5_LOSSES).read_text())
    if (not isinstance(table,dict) or table.get("schema")!="blood.m5.loss.v1" or
            table.get("shape") != list(ARCH) or not isinstance(table.get("errors"),list)
            or len(table["errors"]) != ARCH[0] or not isinstance(table.get("columns"),list)):
        raise ValueError("Incompatible M5 loss table")
    check_provenance(dict(table,layers=table["errors"]),ARCH[0])
    cols=table["columns"]
    base=table.get("fixed")
    if (not isinstance(base,str) or base not in FIT or FIT[base].bits!=4 or not cols or
            any(not isinstance(s,str) or len(s)!=2 or s[0] not in FIT or s[1] not in FIT for s in cols)
            or len(set(cols))!=len(cols)):
        raise ValueError("Unknown precision grid")
    used=sorted(set(base+"".join(cols)))
    if {k:asdict(FIT[k]) for k in used} != table.get("fits"):
        raise ValueError("Calibration and M5 fit settings do not match")
    if type(budget_gb) not in (int,float) or not 0 < budget_gb <= 1000:
        raise ValueError("Enter a finite positive decimal GB budget")
    fixed=fixed_payload(base)
    size=ARCH[1]*ARCH[2]
    def packet(code,units):
        return dict(bits=FIT[code].bits, group=FIT[code].group, bytes=mac_cost(code,units))
    formats=[(packet(g,2*size), packet(d,size)) for g,d in cols]
    layers=[]
    for row in table["errors"]:
        if (not isinstance(row,list) or len(row)!=len(cols)
                or any(type(loss) not in (int,float) or not 0<=loss<math.inf for loss in row)):
            raise ValueError("Invalid per-layer calibration scores")
        layers.append([dict(error=loss,bytes=a["bytes"]+b["bytes"],gate=a,down=b)
                       for loss,(a,b) in zip(row,formats)])
    cap=int(budget_gb*1e9)
    minimum=fixed+sum(min(v["bytes"] for v in layer) for layer in layers)
    if cap<minimum:
        raise ValueError(f"The smallest calibrated payload is {minimum/1e9:.6f} GB. Increase --budget-gb.")
    return table,layers,fixed,cap-fixed


def plan_budget(budget_gb,path=None):
    """Minimize calibration loss within the tensor payload cap."""
    table,layers,fixed,space=precision_grid(budget_gb,path)
    allocation=allocate(layers,space)
    return dict(schema="blood.mlp-plan.v1", **{k:table[k] for k in
                ("source","revision","samples","calibration_sha256")},
                fixed_bytes=fixed,budget_gb=budget_gb,tensor_bytes=fixed+allocation["mlp_bytes"],
                **allocation)


def teacher_data(source,limit):
    import mlx.core as mx
    from quality import read_model, CALIBRATION
    from tokenizers import Tokenizer

    class Capture:
        def __init__(self,layer):
            self.net=layer.mlp
            self.norm=layer.post_feedforward_layernorm
            self.pairs=[]

        def __call__(self,x):
            y=self.net(x)
            self.pairs.append((x,self.norm(y)))
            return y

    model=read_model(source)
    tokenizer=Tokenizer.from_file(str(source/"tokenizer.json"))
    cache=[]
    for layer in model.model.layers:
        fn=Capture(layer)
        cache.append(fn)
        layer.mlp=fn
    digest=hashlib.sha256()
    total=0
    for text in CALIBRATION[:limit]:
        ids=[200000]+tokenizer.encode(text,add_special_tokens=False).ids
        digest.update(np.array(ids,dtype="<u4").tobytes())
        y=model(mx.array([ids]),logits_to_keep=1).logits
        mx.eval(y,*[v for fn in cache for v in fn.pairs[-1]])
        total+=len(ids)
    batches=[]
    for fn in cache:
        x,y=(mx.concatenate(samples,axis=1) for samples in zip(*fn.pairs))
        mx.eval(x,y)
        batches.append((x,y.astype(mx.float32),fn.norm))
    return batches,total,digest.hexdigest()


def linear_pack(tensors,key,k,layout=LAYOUT):
    import mlx.core as mx
    w=tensors[key+".weight"]
    sb=tensors[key+".affine"]
    n,words=w.shape
    bits=words*32//k
    if k*bits!=words*32 or bits not in (3,4) or sb.shape[0]!=n or k%sb.shape[1]:
        raise ValueError(f"Unsupported projection {key}")
    group=k//sb.shape[1]
    if group not in (32,64,128,256):
        raise ValueError(f"Unexpected group in {key}")
    codes=unpack_codes(w.read(),bits,layout)
    pair=unscale16(sb.read()).view("<u2").reshape(n,-1,2)
    g=min(128,group)
    s,b=(mx.array(np.repeat(pair[:,:,i],group//g,axis=1)).view(mx.bfloat16) for i in (0,1))
    weights=mx.array(codes)
    mx.eval(weights,s,b)

    def project(x):
        return mx.quantized_matmul(x,weights,scales=s,biases=b,transpose=True,group_size=g,bits=bits)
    fmt=dict(bits=bits,group=group,bytes=w.size+sb.size)
    return project,fmt


def inspect(source,paths,limit):
    import mlx.core as mx
    from mlx_vlm.models.activations import swiglu
    teacher,total,sha=teacher_data(source,limit)
    gc.collect()
    mx.clear_cache()
    print("Captured",total,"calibration positions across",len(teacher),"layers",flush=True)
    candidates=[]
    manifests=[]
    layouts=[]
    basis=set()
    version=set()
    for p in paths:
        info=json.loads((p/"blood.json").read_text())
        if info.get("layout") not in FRAGMENTS or not info["fused"] or info["network"]!="glimmer1.5":
            raise ValueError("Provide compatible fused fragment target packs")
        version.add((info["source"],info["revision"]))
        manifests.append(info)
        candidates.append(index(p))
        layouts.append(info["layout"])
        basis.add(info.get("quantizer",{}).get("order",{}).get("digest","identity"))
    if len(basis)!=1:
        raise ValueError("Gate and down candidates need the same channel order")
    if len(version)!=1:
        raise ValueError("Inconsistent source revisions")
    meta=source/"snapshot.json"
    if meta.is_file():
        original=json.loads(meta.read_text())
        if (original.get("id"),original.get("sha"))!=next(iter(version)):
            raise ValueError("Teacher and fitted packs have different source revisions")
    layers=[]
    fixed=sum(v.size for k,v in candidates[0].items() if ".mlp." not in k)
    for i,(x,y,norm) in enumerate(teacher):
        up,down={},{}
        for ix,ws in enumerate(candidates):
            for bank,suffix,k in ((up,"gate_up_proj",6656),(down,"down_proj",19968)):
                # Avoid evaluating exact duplicates across different candidates.
                name=f"layers.{i}.mlp.{suffix}"
                payload=ws[name+".weight"],ws[name+".affine"]
                digest=hashlib.sha256()
                for t in payload:
                    digest.update(t.read().view(np.uint8))
                sig=digest.digest()
                if sig in bank:
                    continue
                apply,meta=linear_pack(ws,name,k,layouts[ix])
                bank[sig]=(apply,dict(meta,candidate=ix))
        divisor=mx.sum(mx.square(y)).item()
        results=[]
        for gate,first in up.values():
            values=gate(x)
            left,right=mx.split(values,2,axis=-1)
            a=swiglu(left,right)
            mx.eval(a)
            for reduce,second in down.values():
                recon=norm(reduce(a)).astype(mx.float32)
                loss=mx.sum(mx.square(recon-y)).item()/max(divisor,1e-12)
                results.append(dict(bytes=first["bytes"]+second["bytes"],error=loss,gate=first,down=second))
        layers.append(results)
        if i%8==0 or i==len(teacher)-1:
            print("Layer",i,"options",len(results),"relative MSE",round(min(r["error"] for r in results),6),flush=True)
    repo,revision=next(iter(version))
    return dict(schema="blood.mlp-scores.v1",source=repo,revision=revision,samples=total,
                calibration_sha256=sha,candidates=[p.name for p in paths],recipes=projection_proof(manifests,total),
                fixed_bytes=fixed,layers=layers)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores",type=Path)
    p.add_argument("--source",type=Path,default=BASE/"models"/"source")
    p.add_argument("--fit",type=Path,nargs="+",help="Use checkpoint 0 for all non-MLP tensors")
    p.add_argument("--cases",type=int,default=1024)
    p.add_argument("--budget",type=float,help="Maximum tensor payload, decimal GB")
    p.add_argument("--plan",type=Path)
    p.add_argument("--export-losses",type=Path,help="Save a compact M5 calibration table without weights or prompt text")
    args=p.parse_args()
    if args.cases<1 or bool(args.plan)!=(args.budget is not None):
        p.error("Use a positive case count. Specify --budget and --plan together.")
    if args.fit:
        if args.scores.exists():
            p.error("Use a new path when fitting new scores")
        data=inspect(args.source,args.fit,args.cases)
        args.scores.parent.mkdir(parents=True,exist_ok=True)
        with args.scores.open("x") as f:
            json.dump(data,f,indent=2,allow_nan=False)
    else:
        data=json.loads(args.scores.read_text())
    if args.export_losses:
        save_losses(args.export_losses,export_losses(data))
    if args.plan:
        if data["schema"]!="blood.mlp-scores.v1":
            p.error("Incompatible score table")
        selection=allocate(data["layers"],int(args.budget*1e9)-data["fixed_bytes"])
        plan={k:v for k,v in data.items() if k!="layers"}
        # Keep only independently validated projection choices for the M5 writer.
        export_losses(data)
        plan.update(selection)
        plan.update(schema="blood.mlp-plan.v1",budget_gb=args.budget,
                    tensor_bytes=plan["fixed_bytes"]+selection["mlp_bytes"])
        with args.plan.open("x") as f:
            json.dump(plan,f,indent=2,allow_nan=False)
        print("Plan:",plan["tensor_bytes"],"bytes. Predicted relative block MSE",plan["mean_relative_error"])


if __name__=="__main__":
    main()
