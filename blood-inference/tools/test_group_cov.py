import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import mlx.core as mx
    from group_cov import BlockRefinement
    from quantize_mac import MacQuantizer
except ImportError:
    mx = None


def bf16(x):
    v=np.ascontiguousarray(x,dtype=np.float32).view(np.uint32)
    return ((v + 0x7fff + ((v >> 16)&1)) >> 16).astype(np.uint16)


def as_float(b):
    return (b.astype(np.uint32)<<16).view(np.float32)


def reconstruct(words, pair, bits, group):
    if bits==3:
        # Independent little-endian bitstream oracle, including codes that
        # span two output words at positions 10 and 21 in every 32 values.
        stream=np.unpackbits(words.view(np.uint8),axis=1,bitorder="little")
        q=stream.reshape(len(words),-1,3).astype(np.uint32) @ np.array([1,2,4],np.uint32)
    else:
        shifts=np.arange(32//bits,dtype=np.uint32)*bits
        q=(words[...,None]>>shifts)&((1<<bits)-1)
    q=q.reshape(*pair.shape,group)
    a,b=as_float(pair.view("<u2").reshape(*pair.shape,2)).transpose(2,0,1)
    return as_float(bf16(q*a[...,None]+b[...,None]))


@unittest.skipUnless(mx and mx.metal.is_available(), "needs MLX with a local Apple GPU")
class TestGroupCovariance(unittest.TestCase):
    def setUp(self):
        self.dir=tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root=Path(self.dir.name)
        self.info=dict(block=128,kind="input_second_moment",tokens=91,matrices=["projection"])
        (self.root/"index.json").write_text(json.dumps(self.info))
        self.rng=np.random.default_rng(394)
        x=self.rng.normal(size=(4,91,128)).astype(np.float32)
        h=x.transpose(0,2,1) @ x / 91
        np.save(self.root/"projection.npy",h)

    def test_quadratic_error_never_increases(self):
        refine=BlockRefinement(self.root,mix=.82)
        base=MacQuantizer(round_weights=True)
        w=bf16(self.rng.normal(size=(9,512)))
        w[0]=0
        w[1]=bf16(np.ones(512)*.125)
        seen_gain=False
        for bits,group in [(4,128),(4,64),(8,32),(3,128),(3,64),(3,32)]:
            with self.subTest(bits=bits,group=group):
                H=refine.moments("projection",512,group,.02)
                codes,sb=list(base("projection",w,bits,group))[0]
                polished,stats=refine.polish(mx.array(w).view(mx.bfloat16),
                    mx.array(codes),mx.array(sb),H,bits,group)
                exact=[]
                for packed in (codes,np.array(polished)):
                    e=reconstruct(packed,sb,bits,group)-as_float(w).reshape(9,-1,group)
                    np.testing.assert_array_equal(e[:2],0)
                    exact.append(np.einsum("bij,rbj,rbi->",np.array(H),e,e,dtype=np.float64))
                np.testing.assert_allclose(np.array(stats),exact,atol=1e-6,rtol=5e-5)
                self.assertLessEqual(exact[1],exact[0]+1e-9)
                seen_gain |= exact[1] < .99*exact[0]
        self.assertTrue(seen_gain)

    def test_affine_lattice_refit_never_increases_bf16_block_loss(self):
        changed=False
        for width,group in [(512,128),(512,64),(512,32)]:
            small=BlockRefinement(self.root,mix=.55,limit=10)
            solver=BlockRefinement(self.root,mix=.55,limit=10,pair_steps=4)
            moment=solver.moments("projection",width,group,.02)
            w=bf16(self.rng.standard_normal((17,width))*.2)
            w[0]=0
            w[1]=bf16(np.zeros(width)-.25)
            q,sb=next(MacQuantizer(round_weights=True)("projection",w,4,group))
            args=(mx.array(w).view(mx.bfloat16),mx.array(q),mx.array(sb),moment,4,group)
            raw,ref=small.polish(*args)
            codes,pair,score=solver.solve(*args)
            codes,pair=np.array(codes),np.array(pair)
            def exact(a,b):
                e=reconstruct(a,b,4,group)-as_float(w).reshape(len(w),-1,group)
                return np.einsum("bij,rbj,rbi->rb",np.array(moment),e,e,dtype=np.float64)
            loss=exact(codes,pair)
            old=exact(np.array(raw),sb)
            np.testing.assert_allclose(np.array(score),[float(ref[0]),loss.sum()],atol=2e-6,rtol=7e-5)
            np.testing.assert_array_less(loss,old+1e-10)
            np.testing.assert_array_equal(loss[:2],0)
            self.assertTrue(np.isfinite(loss).all())
            changed |= np.any(sb!=pair) and loss.sum()<old.sum()
            with self.assertRaises(ValueError): solver.polish(*args)
        self.assertTrue(changed)
        for steps in (-1,9):
            with self.assertRaises(ValueError): BlockRefinement(self.root,pair_steps=steps)



    def test_reject_malformed_and_unrelated_projection(self):
        ref=BlockRefinement(self.root)
        with self.assertRaises(ValueError):
            ref.moments("other",512,128,.02)
        with self.assertRaises(ValueError):
            ref.moments("projection",512,256,.02)
        np.save(self.root/"projection.npy",np.full((4,128,128),np.nan))
        with self.assertRaises(ValueError):
            ref.moments("projection",512,128,.02)

    def test_zero_mix_keeps_independent_bf16_grid(self):
        ref=BlockRefinement(self.root, mix=0)
        base=MacQuantizer(round_weights=True)
        w=bf16(self.rng.normal(size=(16,512)))
        H=ref.moments("projection",512,128,.02)
        q,a=list(base("projection",w,4,128))[0]
        after,score=ref.polish(mx.array(w).view(mx.bfloat16),mx.array(q),mx.array(a),H,4,128)
        np.testing.assert_array_equal(np.array(after),q)
        self.assertEqual(score[0].item(),score[1].item())


if __name__=="__main__":
    unittest.main()
