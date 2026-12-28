"""Round-trip Q3, independently verify every M5 register lane and group."""
import unittest
import numpy as np
from tile_mac import pack3_16, unpack3_16, pack_pairs, unscale16, is_fragment, MIXED, LAYOUT, ROW_MAJOR, LANES, zip3_16, unzip3_16, pack3_lanes, unpack_codes


class StripTests(unittest.TestCase):
    def test_lane_mapping(self):
        rng=np.random.default_rng(513)
        for n,k in [(16,64),(32,256),(48,6656),(64,19968)]:
            q=rng.integers(8,size=(n,k),dtype=np.uint8)
            bits=(q[...,None] >> np.arange(3,dtype=np.uint8)) & 1
            raw=np.packbits(bits.reshape(n,-1),axis=1,bitorder="little").view("<u4")
            sb=rng.integers(1<<32,size=(n,k//64),dtype=np.uint32)
            blocks=list(pack_pairs(raw,sb,True,chunk=16,bits=3))
            encoded=np.concatenate([v[0] for v in blocks])
            affine=np.concatenate([v[1] for v in blocks])
            np.testing.assert_array_equal(unpack3_16(encoded),raw)
            np.testing.assert_array_equal(unscale16(affine),sb)
            self.assertTrue(encoded.flags.c_contiguous)
            self.assertEqual(encoded.nbytes,n*k*3//8)
            # Use byte offsets and lane coordinates as in the MSL, without
            # relying on any of the transposes under test.
            strips=encoded.view("u1").reshape(n//16,k//64,384)
            for lane in range(32):
                row=((lane>>1)&3)+((lane>>2)&4)
                col=4*(lane&1)+(lane&8)
                off=lane+32*np.arange(4)
                code=(strips[:,:,:256].view("<u2")[:,:,off].astype("<u4") |
                      (strips[:,:,256:][:,:,off].astype("<u4")<<16)).reshape(n//16,k//16)
                for side in (0,1):
                    values=(code[...,None]>>(side*12+np.arange(4,dtype="<u4")*3))&7
                    np.testing.assert_array_equal(values,q[row+8*side::16].reshape(n//16,-1,16)[:,:,col:col+4])

    def test_triples(self):
        """Match the Metal register mapping without calling the inverse transform."""
        rng = np.random.default_rng(1906)
        for n,k,group in [(16,64,64), (48,512,256), (64,6656,128), (32,19968,64)]:
            with self.subTest(n=n,k=k,group=group):
                q = rng.integers(8, size=(n,k), dtype=np.uint8)
                bits = (q[...,None] >> np.arange(3,dtype=np.uint8)) & 1
                raw = np.packbits(bits.reshape(n,-1), axis=1, bitorder="little").view("<u4")
                sb = rng.integers(1<<32, size=(n,k//group), dtype=np.uint32)
                old = pack3_16(raw)
                encoded = pack3_lanes(raw)
                np.testing.assert_array_equal(zip3_16(old), encoded)
                np.testing.assert_array_equal(unzip3_16(encoded), old)
                np.testing.assert_array_equal(unpack_codes(encoded,3,LANES), raw)
                self.assertEqual(encoded.nbytes, 3*n*k//8)
                self.assertTrue(encoded.flags.c_contiguous)
                chunks = list(pack_pairs(raw,sb,True,chunk=16,bits=3,lanes=True))
                np.testing.assert_array_equal(np.concatenate([w for w,_ in chunks]),encoded)
                aff = np.concatenate([s for _,s in chunks]).reshape(n//16,k//group,8,2)
                # First three tiles sit in three aligned 128-byte planes.
                # One byte in each plane completes the fourth tile.
                triples = encoded.reshape(n//16,k//64,3,32)
                tiles = np.empty((n//16,k//64,4,32),dtype=np.uint32)
                tiles[:,:,:3] = triples & 0xffffff
                tiles[:,:,3] = np.sum((triples>>24) << np.array([0,8,16],dtype="<u4")[None,None,:,None],
                                      axis=2,dtype=np.uint32)
                for lane in range(32):
                    row = ((lane>>1)&3)+((lane>>2)&4)
                    col = 4*(lane&1)+(lane&8)
                    codes = tiles[:,:,:,lane].reshape(n//16,k//16)
                    for side in (0,1):
                        values = (codes[...,None] >> (side*12+np.arange(4,dtype="<u4")*3)) & 7
                        target = q[row+side*8::16].reshape(n//16,k//16,16)
                        np.testing.assert_array_equal(values,target[:,:,col:col+4])
                        np.testing.assert_array_equal(aff[:,:,row,side],sb[row+side*8::16])

    def test_triple_format_guards(self):
        w = np.arange(16*6,dtype=np.uint32).reshape(16,6)
        self.assertTrue(is_fragment(LANES,"mlp",3))
        self.assertTrue(is_fragment(LANES,"mlp",4))
        self.assertFalse(is_fragment(LANES,"embed_tokens",4))
        self.assertFalse(is_fragment(LANES,"mlp",8))
        with self.assertRaises(ValueError):
            is_fragment(LANES,"embed_tokens",3)
        for invalid in w[:15], w[:,:5], w.astype("<u2"), w.ravel(), w[:0]:
            for fn in zip3_16, unzip3_16, pack3_lanes:
                with self.assertRaises(ValueError):
                    fn(invalid)
        for bits,tiled in [(3,False),(4,True),(8,False)]:
            with self.assertRaises(ValueError):
                list(pack_pairs(w,w,tiled,bits=bits,lanes=True))
        for layout in (LAYOUT,ROW_MAJOR):
            with self.assertRaises(ValueError):
                unpack_codes(w,3,layout)

    def test_format_guard(self):
        self.assertTrue(is_fragment(MIXED,"proj",3))
        self.assertTrue(is_fragment(MIXED,"proj",4))
        self.assertFalse(is_fragment(MIXED,"embed_tokens",4))
        with self.assertRaises(ValueError): is_fragment(MIXED,"embed_tokens.weight",3)
        for layout in (LAYOUT,ROW_MAJOR):
            with self.assertRaises(ValueError): is_fragment(layout,"proj",3)
        for dims in [(16,3),(19,6),(0,6)]:
            with self.assertRaises(ValueError): pack3_16(np.zeros(dims,dtype=np.uint32))
