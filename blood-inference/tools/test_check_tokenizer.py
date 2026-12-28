"""Decoder oracle fixtures accept both CLI and measured continuations."""
import unittest

from check_tokenizer import generated_ids, oracle_timings


class GeneratedStreams(unittest.TestCase):
    def test_native_or_benchmark_records_keep_every_id(self):
        self.assertEqual(generated_ids({"token_ids":[0,311,100]},512),(0,311,100))
        self.assertEqual(generated_ids({"ids":[2,4],"stats":{"tokens":2}},5),(2,4))
        self.assertEqual(generated_ids({"token_ids":[]},512),())

    def test_reject_incomplete_conflicting_or_out_of_vocabulary_data(self):
        for row in [{},{"ids":None},{"ids":[True]},{"ids":[2,512]},{"token_ids":[-1]},
                    {"ids":[0],"token_ids":[7]},{"ids":[3,2],"stats":{"tokens":15}}]:
            with self.subTest(row=row),self.assertRaises(ValueError):
                generated_ids(row,512)


class TimingGuards(unittest.TestCase):
    def test_reference_timing_requires_identical_ids_and_bytes(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        class Check:
            def encode(self,text,add_special_tokens):
                return SimpleNamespace(ids=list(text.encode()))
            def decode(self,ids,skip_special_tokens):
                return bytes(ids).decode()
        with patch("check_tokenizer.time.monotonic_ns",side_effect=[0,400,500]):
            row=oracle_timings(Check(),"abc",[97,98,99],2)
        self.assertEqual(row["encode_ns"],400)
        self.assertEqual(row["decode_ns"],100)
        self.assertEqual(row["encode_mtok_s"],15.)
        with self.assertRaises(ValueError):oracle_timings(Check(),"abc",[97,98,98],2)
        with self.assertRaises(ValueError):oracle_timings(Check(),"",[],1)


if __name__=="__main__":
    unittest.main()
