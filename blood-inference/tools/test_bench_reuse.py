import unittest

from bench_reuse import workloads, check


def record(cached=False):
    return dict(stats=dict(prompt=256, tokens=3, first_ns=18_000 if cached else 221_000_000,
                           prefill_ns=18_000 if cached else 221_000_000,
                           reused=256 if cached else 0, prefilled=0 if cached else 256,
                           tokenizer_hits=256 if cached else 0, gpu_prefill_ns=0 if cached else 210_000_000,
                           encoded_ns=1100, visible_ns=30_000_000 if cached else 222_000_000, decode_ns=90_000_000),
                ids=[4,5,6])


class ReuseTests(unittest.TestCase):
    def test_list_order_includes_window_edits(self):
        rows=list(workloads([2304],[],2,True))
        self.assertEqual([x[1] for x in rows],["initial","repeat","repeat","edit","append","restore"])
        self.assertEqual(rows[0][2], rows[-1][2])
        self.assertNotEqual(rows[2][2],rows[3][2])
        self.assertTrue(rows[4][2].startswith(rows[0][2]))

    def test_cold_and_replay(self):
        a=check(record(),256,False,None)
        b=check(record(True),256,True,[4,5,6])
        self.assertEqual(a["ids_sha256"],b["ids_sha256"])
        self.assertEqual(b["gpu_ms"],0)
        self.assertEqual(b["first_us"],18)
        self.assertEqual(b["new"],0)

    def test_rejects_stale_history_bad_ids_and_hidden_cache_hits(self):
        for base,patch in [(True,dict(prefilled=1)),(True,dict(gpu_prefill_ns=1)),(False,dict(tokens=2)),
                           (False,dict(gpu_prefill_ns=0)),(False,dict(encoded_ns=-1)),(True,dict(prefill_ns=20_000)),
                           (True,dict(visible_ns=501)),(True,dict(decode_ns=-5))]:
            x=record(base)
            x["stats"].update(patch)
            with self.assertRaises(ValueError):
                check(x,256,base,None)
        with self.assertRaisesRegex(ValueError,"offset 1"):
            check(record(True),256,True,[4,6,6])
        with self.assertRaisesRegex(ValueError,"offset 2"):
            check(record(True),256,True,[4,5])
        with self.assertRaises(ValueError):
            check(record(True),256,False,None)
        with self.assertRaises(ValueError):
            check(record(),255,False,None)

    def test_partial_has_separate_tokenizer_and_kv_counts(self):
        x=record()
        x["stats"].update(reused=255,prefilled=1,tokenizer_hits=239)
        row=check(x,256,True,[4,5,6])
        self.assertEqual(row["new"],1)
        self.assertEqual(row["tokenizer_hits"],239)
