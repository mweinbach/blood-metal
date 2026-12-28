#!/usr/bin/env python3
"""Collect local DFlash-2 projection energies with the same target as Blood.

A speculative row is a noisy mask and has very different statistics from a
committed context row. Give the two projections their own calibrations even
when they will ultimately be concatenated into the same physical QKV tile.
This optional offline experiment uses the local MLX reference solely to
provide activations. The inference runtime has no Python or MLX dependency.
"""
import argparse
import json
from pathlib import Path

from quality import CALIBRATION, read_model, load_packed, Tokenizer, Probe
from mac_pack import BASE, index
from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel
import mlx.core as mx
import numpy as np


def observe(target, source, tokenizer, examples=CALIBRATION, interval=5, width=16, covariance=0):
    if not 1<=interval<=16 or not 2<=width<=16:
        raise ValueError("Choose an assistant width in 2..16 and a positive stride up to 16")
    params=json.loads((source/"config.json").read_text())
    config=DFlash2Config.from_dict(params)
    assistant=DFlash2DraftModel(config)
    arrays={}
    for file in sorted(source.glob("*.safetensors")):
        arrays.update(mx.load(str(file)))
    assistant.load_weights(list(assistant.sanitize(arrays).items()),strict=True)
    mx.eval(assistant.parameters())
    assistant.bind(target)
    # MLX only fuses the context GEMMs when K/V are bare nn.Linear modules.
    # These probes must see both the committed features and the noisy inputs.
    stats={}
    def hook(module, attr, key):
        setattr(module,attr,Probe(getattr(module,attr),key,stats,covariance))
    hook(assistant,"fc","fc.weight")
    for i, layer in enumerate(assistant.layers):
        for path, keys in (("self_attn",("q","k","o")),("mlp",("gate","down"))):
            for projection in keys:
                attr=projection+"_proj"
                hook(getattr(layer,path),attr,f"layers.{i}.{path}.{attr}.weight")
    tokens=rounds=0
    taps=config.target_layer_ids
    for i,text in enumerate(examples):
        ids=[200000]+tokenizer.encode(text,add_special_tokens=False).ids
        output=target(mx.array([ids]),capture_layer_ids=taps,logits_to_keep=1)
        if len(output.hidden_states)!=len(taps):
            raise ValueError("Missing target taps")
        features=mx.concatenate(output.hidden_states,axis=-1)
        mx.eval(features)
        cache=assistant.make_cache()
        prev=0
        for at in range(interval,len(ids),interval):
            noise=mx.array([[ids[at]]+[config.mask_token_id]*(width-1)])
            h=assistant._hidden(noise,features[:,prev:at],cache)
            mx.eval(h,*stats.values())
            prev=at
            rounds+=1
        tokens+=prev
        print(f"sample {i+1}, {tokens} context tokens, {rounds} blocks",flush=True)
    if not rounds:
        raise ValueError("No DFlash-2 calibration blocks")
    tensors=index(source)
    out={}
    for key,v in stats.items():
        a=np.asarray(v)
        if covariance:
            if not np.isfinite(a).all():
                raise ValueError(f"Non-finite assistant second moment at {key}")
            out[key+"#moment"]=a
            a=np.diagonal(a,axis1=-2,axis2=-1).reshape(-1)
        if key not in tensors or a.shape!=(tensors[key].shape[-1],) or not np.isfinite(a).all() or a.min()<0 or a.mean()<=0:
            raise ValueError(f"Invalid assistant activation energy for {key} {a.shape}")
        out[key]=a.astype(np.float32)/float(a.mean())
    measured=sum(name.endswith(".weight") for name in out)
    if measured!=26:
        raise ValueError(f"Expected 26 unique assistant inputs, got {measured}")
    return dict(**out,tokens=np.array(tokens),blocks=np.array(rounds),width=np.array(width),stride=np.array(interval))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--target",type=Path,default=BASE/"models/source")
    p.add_argument("--base",type=Path,default=BASE/"models/target")
    p.add_argument("--source",type=Path,default=BASE/"models/source-draft")
    p.add_argument("--stride",type=int,default=5)
    p.add_argument("--block",type=int,default=16)
    p.add_argument("--quick",action="store_true")
    args=p.parse_args()
    if args.output.exists():
        p.error(f"Output already exists: {args.output}")
    target=load_packed(args.base,args.target) if (args.target/"blood.json").is_file() else read_model(args.target)
    tok=Tokenizer.from_file(str(args.target/"tokenizer.json"))
    energy=observe(target,args.source,tok,CALIBRATION[:1] if args.quick else CALIBRATION,args.stride,args.block)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("xb") as f:
        np.savez(f,**energy,target=np.array(args.target.name))
    print(args.output,len(energy)-4,"measured projections",flush=True)


if __name__=="__main__":
    main()
