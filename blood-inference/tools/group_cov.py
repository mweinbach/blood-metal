"""Blockwise post-fit compensation for the BF16 affine Metal layout.

The input second moment of one block is shared by every output row. For a
row's rounding residual e we minimize e.T @ H @ e by changing one code at a
time. With g = H @ e, the exact change for code i and weight step d is
d * (2 * g[i] + H[i,i] * d). Updating g then costs one matrix column.
The storage and inference kernels are unchanged.
"""
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np


class BlockRefinement:
    def __init__(self, path, mix=.7, limit=16, pair_steps=0):
        self.path=Path(path)
        contents=(self.path/'index.json').read_bytes()
        self.provenance=hashlib.sha256(contents).hexdigest()
        info=json.loads(contents)
        if (info.get("kind")!="input_second_moment" or
            info.get("block") not in (32,64,128,256) or not info.get("tokens")):
            raise ValueError("Expected input moments from quality.py --covariance")
        if not 0<=mix<=1 or not 1<=limit<=256:
            raise ValueError("Correlation mix must be in 0..1 and refinement budget in 1..256")
        if not 0<=pair_steps<=8:
            raise ValueError("Coefficient lattice budget must be in 0..8")
        self.pair_steps=pair_steps
        self.mix=mix
        self.limit=limit
        self.n=info["tokens"]
        self.keys=frozenset(info["matrices"])
        self.block=info["block"]
        self.kernel=mx.fast.metal_kernel(
            name="blood_block_refine", input_names=["w","codes","affine","h"],
            output_names=["result","scores","pairs"],
            source=Path(__file__).with_name("refine_codes.metal").read_text(),
        )

    def moments(self, name, width, group, damp):
        if name=="embed_tokens.weight":
            return None
        if name not in self.keys or group>self.block or self.block % group or width % self.block:
            raise ValueError(f"No {group}-channel calibration for {name}")
        source=np.load(self.path/(name+".npy"), mmap_mode="r",allow_pickle=False)
        if source.shape!=(width//self.block,self.block,self.block):
            raise ValueError(f"Calibration shape mismatch: {name}")
        # Select principal submatrices if a layer uses shorter affine groups.
        a=np.concatenate([source[:,i:i+group,i:i+group][:,None]
                          for i in range(0,self.block,group)],axis=1).reshape(-1,group,group)
        diag=a.diagonal(axis1=-2,axis2=-1).copy()
        if (not np.isfinite(a).all() or diag.min()<0 or diag.mean()<=0
            or not np.allclose(a,a.transpose(0,2,1),atol=1e-5,rtol=1e-4)):
            raise ValueError(f"Nonfinite or inconsistent second moment: {name}")
        # Interpolate a PSD matrix with its diagonal to reduce overfitting.
        # Restore the original diagonal, add ridge regularization, then
        # normalize to match the activation-weighted affine search.
        gain=1/float(diag.mean())
        a*=self.mix*gain
        indices=np.arange(group)
        a[:,indices,indices]=diag*gain+damp
        return mx.array(a/(1+damp),dtype=mx.float32)

    def polish(self, weights, codes, affine, h, bits, group):
        if self.pair_steps:
            raise ValueError("Use solve() to keep the updated coefficients")
        packed,_,stats=self.solve(weights,codes,affine,h,bits,group)
        return packed,stats

    def solve(self, weights, codes, affine, h, bits, group):
        n,k=weights.shape
        count=n*k//group
        if bits not in (3,4,8) or k%group or group not in (32,64,128,256):
            raise ValueError("Incompatible block dimensions")
        if h.shape!=(k//group,group,group) or affine.shape!=(n,k//group) or codes.shape!=(n,k*bits//32):
            raise ValueError("Incompatible refinement tensors")
        result,stats,params=self.kernel(inputs=[weights,codes,affine,h],
            template=[("WIDTH",k),("G",group),("BITS",bits),("LIMIT",self.limit),("PAIR_STEPS",self.pair_steps)],
            grid=(count*32,1,1),threadgroup=(min(128,count*32),1,1),
            output_shapes=[codes.shape,(count,2),affine.shape],output_dtypes=[mx.uint32,mx.float32,mx.uint32])
        return result,params,mx.sum(stats,axis=0)
