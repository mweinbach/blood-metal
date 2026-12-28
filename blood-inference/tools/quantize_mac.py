#!/usr/bin/env python3
"""Activation-weighted affine PTQ for Muse Glimmer and DFlash-2 on Apple GPUs.

Search the scale/offset directly in the BF16 grids consumed by the decoder.
At no point is the checkpoint expanded into a second full BF16 model.
"""
import argparse
import json
from pathlib import Path
import sys

import mlx.core as mx
import numpy as np

from tile_mac import LAYOUT, MIXED, ROW_MAJOR
from mac_pack import BASE, run


def calibration_key(key):
    if '.self_attn.' in key and not key.endswith('.o_proj.weight'):
        return key.split('.self_attn.')[0]+'.self_attn.q_proj.weight'
    return key.replace('.mlp.up_proj.', '.mlp.gate_proj.')


class MacQuantizer:
    def __init__(self, energy=None, trials=5, steps=3, damp=0.02, chunk=512, *, round_weights=False, refinement=None):
        self.energy = {}
        if energy is not None:
            with np.load(energy, allow_pickle=False) as data:
                self.energy = dict(data)
        self.trials, self.steps = trials, steps
        self.chunk = chunk
        self.round_weights = round_weights
        self.refinement = refinement
        self.initial_block_loss = self.final_block_loss = 0.0
        self.damp = damp
        self.baseline = self.loss = self.size = 0
        self.summary = {}
        self.kernel = mx.fast.metal_kernel(
            name="blood_group_fit", input_names=["weights", "importance_vec"],
            output_names=["packed", "coeff", "errors"],
            source=Path(__file__).with_name("fit_affine.metal").read_text(),
        )

    def importance(self, key, width):
        name = self.stat_key(key)
        if name not in self.energy:
            if self.energy and key != "embed_tokens.weight":
                raise ValueError(f"Missing calibration for {key}")
            return mx.ones((width,),dtype=mx.float32)
        a = self.energy[name]
        if a.shape != (width,) or not np.isfinite(a).all() or a.min() < 0 or a.mean() <= 0:
            raise ValueError(f"Invalid activation energy for {key}")
        return mx.array((a/a.mean() + self.damp) / (1+self.damp), dtype=mx.float32)

    def stat_key(self, key):
        # Draft Q consumes noisy rows. K and V additionally consume the
        # cached target features. Prefer exact measurements when available.
        name = key if key in self.energy else calibration_key(key)
        if ".self_attn.v_proj." in key and name!=key:
            k=key.replace(".v_proj.",".k_proj.")
            if k in self.energy:
                name=k
        return name

    def __call__(self, key, arr, bits, group):
        rows, width = arr.shape
        if arr.dtype != np.uint16 or group not in (32,64,128,256) or bits not in (3,4,8) or width % group:
            raise ValueError(f"Unsupported BF16 input {key} {arr.shape} or group size")
        energy = self.importance(key,width)
        total = np.zeros(2,dtype=np.float64)
        block = np.zeros(2,dtype=np.float64)
        cov = self.refinement.moments(self.stat_key(key), width, group, self.damp) if self.refinement else None
        if cov is not None:
            mx.eval(cov)
        for start in range(0,rows,self.chunk):
            tile = mx.array(arr[start:start+self.chunk]).view(mx.bfloat16)
            r = tile.shape[0]
            count = r*(width//group)
            codes, affine, errors = self.kernel(
                inputs=[tile,energy],
                template=[("WIDTH",width),("BITS",bits),("G",group),("TRIALS",self.trials),("STEPS",self.steps),("ROUND_WEIGHTS",self.round_weights)],
                grid=(count*32,1,1), threadgroup=(128,1,1),
                output_shapes=[(r,width*bits//32),(r,width//group),(count,2)],
                output_dtypes=[mx.uint32,mx.uint32,mx.float32])
            mse = mx.sum(errors,axis=0)
            if cov is not None:
                codes,affine,score2=self.refinement.solve(tile,codes,affine,cov,bits,group)
                mx.eval(codes,affine,mse,score2)
                pair=np.array(score2)
                if (not np.isfinite(pair).all() or pair[1]>pair[0]*1.00001+1e-12 or
                        pair[1]<-max(1e-8,1e-4*pair[0])):
                    raise ValueError(f"Invalid covariance score in {key}: {pair}")
                block += pair
            else:
                mx.eval(codes,affine,mse)
            score = np.array(mse)
            if not np.isfinite(score).all() or score[1] > score[0]*1.00001:
                raise ValueError(f"Invalid rounded affine fit in {key}")
            total += score
            yield np.array(codes), np.array(affine)
        self.baseline += float(total[0])
        self.loss += float(total[1])
        self.size += arr.size
        self.summary[key] = dict(bits=bits, group=group, values=arr.size, minmax=total[0].item(), fit=total[1].item())

        if cov is not None:
            self.initial_block_loss+=block[0]
            self.final_block_loss+=block[1]
            self.summary[key].update(block_initial=float(block[0]),block_final=float(block[1]))

    def report(self):
        if not self.size:
            raise ValueError("Exhaust the matrix iterator before scoring the fit")
        block=None
        if self.refinement:
            block=dict(method="greedy-quadratic-v2" if self.refinement.pair_steps else "greedy-quadratic-v1",mix=self.refinement.mix,pair_steps=self.refinement.pair_steps,
                       limit=self.refinement.limit,samples=self.refinement.n,block=self.refinement.block,
                       change_pct=100*(1-self.final_block_loss/max(1e-30,self.initial_block_loss)),
                       index_sha256=self.refinement.provenance)
        return dict(refinement=block,round_weights=self.round_weights,trials=self.trials, iterations=self.steps, damp=self.damp, samples=int(self.energy.get('tokens',0)),
                    values=self.size, minmax_mse=self.baseline/self.size, fitted_mse=self.loss/self.size,
                    reduction_pct=100*(1-self.loss/max(1e-30,self.baseline)), matrices=self.summary)


def policy(profile, group):
    def select(name):
        if profile in ("compact","lean"):
            # Keep the vocabulary and all attention/gating paths at four
            # bits. A Q3 strip fits the widest two MLP inputs without
            # decoding a fourth source byte per lane at inference time.
            if ".mlp." in name:
                if profile=="lean" or not name.endswith(".down_proj.weight"):
                    return 3,group
            return 4,128
        if profile == "uniform":
            return 4,group
        if name.endswith("lm_head.weight"):
            return (8,128) if profile == "precise" else (4,64)
        if ".self_attn." in name or name in {"embed_tokens.weight","fc.weight"}:
            return 4,64 if profile == "precise" else 128
        if name.endswith("mlp.down_proj.weight"):
            return 4,128
        return 4,group
    return select


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--calibration",type=Path)
    p.add_argument("--profile",choices=("uniform","balanced","precise","compact","lean"),default="balanced")
    p.add_argument("--group",type=int,choices=(32,64,128,256),default=256)
    p.add_argument("--trials",type=int,choices=range(1,9),default=5)
    p.add_argument("--steps",type=int,choices=range(0,9),default=3)
    p.add_argument("--damp",type=float,default=.02)
    p.add_argument("--round-weights",action="store_true",help="score affine candidates after the BF16 projection rounding step")
    p.add_argument("--moments",type=Path,help="blockwise input moments collected by quality.py")
    p.add_argument("--mix",type=float,default=.7,help="interpolate from the diagonal (0) to the full measured block (1)")
    p.add_argument("--moves",type=int,default=16,help="maximum one-code changes per group")
    p.add_argument("--pair-steps",type=int,choices=range(9),default=0,
                   help="also try neighboring BF16 affine pairs, checked against the block loss")
    p.add_argument("--metal16",action="store_true",help="Pack Q4 projections in the M5 cooperative layout")
    args=p.parse_args()
    if not 0<=args.damp<=1:
        p.error("Damping must be between 0 and 1")
    compact=args.profile in ("compact","lean")
    if compact and not args.metal16:
        p.error("Q3 requires --metal16. Use --group 64 or 128 for compact profiles.")
    block=None
    if args.pair_steps and not args.moments:
        p.error("--pair-steps requires measured --moments")
    if args.moments:
        from group_cov import BlockRefinement
        block=BlockRefinement(args.moments,args.mix,args.moves,args.pair_steps)
        if not args.calibration:
            p.error("--moments also requires diagonal --calibration from the same teacher")
    fitter=MacQuantizer(args.calibration,args.trials,args.steps,args.damp,
                        round_weights=args.round_weights,refinement=block)
    run(args.source,args.output,"bf16-"+args.profile,args.group,quantizer=fitter,profile=policy(args.profile,args.group),layout=MIXED if compact else LAYOUT if args.metal16 else ROW_MAJOR)


if __name__=="__main__":
    main()
