"""Run with python -m unittest discover -s blood-inference/tools."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
from mac_pack import Writer, index, compact_affine, projections, PAGE


class PackingTests(unittest.TestCase):
    def test_exact_coefficients(self):
        a = np.arange(32,dtype="<u2").reshape(4,-1)
        b = a + 100
        x = np.repeat(a,4,axis=1)
        y = np.repeat(b,4,axis=1)
        packed = compact_affine(x,y,256)
        self.assertTrue(np.array_equal(packed, a.astype(np.uint32) + (b.astype(np.uint32)<<16)))
        x[-1,-1] +=1
        with self.assertRaisesRegex(ValueError,"smaller group"):
            compact_affine(x,y,256)

    def test_fused_projections(self):
        keys = [f"layers.7.self_attn.{p}_proj.weight" for p in ("q","k","v","gate")]
        out,names = projections(keys[0], keys, False, True)
        self.assertEqual(out, "layers.7.self_attn.qkvg_proj.weight")
        self.assertEqual(names,keys)
        self.assertEqual(projections(keys[1], keys, False, True), (None,[]))
        with self.assertRaises(ValueError):
            projections(keys[0],keys[:-1],False,True)
        self.assertEqual(projections(keys[0],keys[:-1],True,True)[1],keys[:-1])

    def test_header_and_offsets(self):
        writer = Writer({})
        writer.add("a",(32,8),"U32")
        writer.add("b",(32,2),"BF16")
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)/"model.safetensors"
            writer.begin(dest)
            self.assertEqual(writer.offset%PAGE,0)
            arr = np.arange(256,dtype="<u4").reshape(32,8)
            with dest.open("r+b") as f:
                writer.write(f,"a",arr[16:],arr[:16].nbytes)
                writer.write(f,"a",arr[:16])
                with self.assertRaises(ValueError):
                    writer.write(f,"a",arr,4)
            self.assertTrue(np.array_equal(index(Path(d))['a'].read(),arr))

    def test_metal_fit(self):
        try:
            import mlx.core as mx
            if not mx.metal.is_available():
                self.skipTest("requires Metal GPU")
        except ImportError:
            self.skipTest("requires MLX")
        from quantize_mac import MacQuantizer
        rng = np.random.default_rng(50)
        values = rng.normal(size=(16,512)).astype(np.float32)
        values[0,:] = 0
        values[1,:] = 3
        arr = (values.view(np.uint32)>>16).astype("<u2")
        x = (arr.astype(np.uint32)<<16).view(np.float32)
        fitter = MacQuantizer(trials=4,steps=2)
        for bits in (4,8):
            for group in (32,64,128,256):
                codes, sb = next(fitter("test",arr,bits,group))
                scale,bias = (sb.view("<u2").reshape(*sb.shape,2).astype(np.uint32)<<16).view(np.float32).transpose(2,0,1)
                q = ((codes[:,:,None] >> (bits*np.arange(32//bits))) & ((1<<bits)-1)).reshape(*scale.shape,group)
                decoded = (scale[:,:,None]*q+bias[:,:,None]).reshape(x.shape)
                np.testing.assert_array_equal(decoded[:2],x[:2])
                self.assertLess(np.mean((decoded-x)**2), .02 if bits==4 else .0001)


if __name__=="__main__":
    unittest.main()
