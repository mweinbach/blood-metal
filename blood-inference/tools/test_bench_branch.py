"""CPU unit tests for two-path measurements and signed comparison exports."""
from copy import deepcopy
import unittest

from bench_branch import parse_mode, schedule, summarize_rounds


class ForkReport(unittest.TestCase):
    def test_grid(self):
        configs=[(0,0),(2,3500),(5,1600)]
        rows=list(schedule(configs,["a","b","c","d"],2))
        self.assertEqual(len(rows),24)
        self.assertEqual(len(set(rows)),24)
        for repeat in (0,1):
            for case in "abcd":
                self.assertEqual(sorted(v for n,c,v in rows if n==repeat and c==case),configs)
        self.assertEqual([v for n,c,v in rows if n==0 and c=="a"],
                         [v for n,c,v in rows if n==1 and c=="b"][::-1])

    def test_options(self):
        self.assertEqual(parse_mode("2:3500"),(2,3500))
        self.assertEqual(parse_mode("0:0"),(0,0))
        for mode in ("1","2:3:7","0:8","9:100","1:-1","1:65000","1:inf"):
            with self.assertRaises(ValueError):parse_mode(mode)

    def test_score_trace_is_checked_and_ids_are_dropped(self):
        from measure_blood import round_fields
        line = ("round=0 width=16 primary=12 fork=2 diverted=1 margin=250 "
                "primary_count=2 first_miss_rank=2 gaps=[65535, 250, 9000, 625, 0, 500, 750, 1500, 64000, 375, 187] "
                "draft=[42, 7] target=[7, 11] accepted=3 gpu_ns=1903")
        sample = round_fields(line)
        self.assertEqual(sample["gaps"][:2], [65535,250])
        self.assertEqual(sample["first_miss_rank"],2)
        self.assertNotIn("draft",sample)
        self.assertNotIn("target",sample)
        for before, after in [("65535","64001"),("250,","210,"),("margin=250","margin=1250"),
                              ("accepted=3","accepted=1"),("diverted=1","diverted=0"),
                              ("fork=2","fork=0"),("rank=2","rank=3"),("187]","187 600]")]:
            with self.subTest(field=before, replacement=after), self.assertRaises(ValueError):
                round_fields(line.replace(before,after))
        plain = ("round=1 width=8 primary=8 fork=0 diverted=0 margin=0 primary_count=3 "
                 "first_miss_rank=0 gaps=[] accepted=2 gpu_ns=1919")
        self.assertEqual(round_fields(plain)["gaps"],[])
        self.assertNotIn("gaps",round_fields("round=0 width=16 accepted=3 gpu_ns=1080"))

    def test_second_route_is_an_independent_logical_path(self):
        from measure_blood import round_fields
        sample = ("round=0 width=16 primary=10 fork=3 diverted=1 margin=1250 "
                  "primary_count=3 first_miss_rank=3 root=3 extra=3 extra_rank=3 "
                  "extra_row=14 winner=2 gaps=[6000, 3750, 1250, 625, 0, 500, 750, 1500, 8000] "
                  "draft=[2, 4, 7] target=[4, 7, 8] accepted=4 gpu_ns=100020")
        event = round_fields(sample)
        self.assertEqual(event["winner"], 2)
        self.assertEqual(event["first_miss_rank"], 3)
        later = sample.replace("rank=3","rank=2").replace("root=3","root=1")
        self.assertEqual(round_fields(later)["extra"], 3)
        for bad, value in (("rank=3","rank=2"), ("winner=2","winner=1"), ("extra=3","extra=0"),
                           ("accepted=4","accepted=5"), ("extra_row=14","extra_row=10"),
                           ("winner=2","winner=3"), ("root=3","root=1"), ("diverted=1","diverted=2")):
            with self.subTest(field=bad), self.assertRaises(ValueError):
                round_fields(sample.replace(bad,value))


    def test_only_first_rejection_counts_for_ranking(self):
        from bench_branch import candidate_diagnostics
        branch = dict(primary=6, fork=2, diverted=1, first_miss_rank=2, primary_count=2,
                      gaps=[3000,1000,0,0,65535])
        all_ok = dict(primary=5,fork=0,diverted=0,first_miss_rank=0,primary_count=5,
                      gaps=[6250,65535,10000,570])
        doc = candidate_diagnostics([branch,all_ok,dict(gaps=[])])
        self.assertEqual((doc["rounds"],doc["rejections"],doc["second"],doc["recovered"]), (2,1,1,1))
        self.assertEqual(sum(z["verified"] for z in doc["margins"]),6)
        self.assertEqual(sum(z["accepted"] for z in doc["margins"]),5)
        self.assertEqual(doc["margins"][1]["second"],1)
        self.assertEqual(doc["margins"][-1]["accepted"],1)
        self.assertEqual(doc["margins"][0]["verified"],0)
        for miss in (dict(primary_count=0),dict(gaps=[0]),dict(first_miss_rank=1)):
            with self.assertRaises(ValueError):
                candidate_diagnostics([branch|miss])

    def test_only_successful_alternates_contribute_extra_matches(self):
        row=dict(stats=dict(rounds=4),rounds=[
            dict(round=0,width=16,primary=12,fork=6,diverted=1,accepted=8),
            dict(round=1,width=16,primary=12,fork=5,diverted=0,accepted=1),
            dict(round=2,width=16,primary=16,fork=0,diverted=0,accepted=15),
            dict(round=3,width=6,primary=6,fork=0,diverted=0,accepted=3)])
        self.assertEqual(summarize_rounds(row,4),dict(forks=2,taken=1,extra_matches=3,alternate_rows=8))
        for key,bad in [("width",15),("primary",0),("fork",0),("accepted",5),("accepted",10),("diverted",2)]:
            with self.subTest(field=key,value=bad):
                copy=deepcopy(row)
                copy["rounds"][0][key]=bad
                with self.assertRaises(ValueError):summarize_rounds(copy,4)
        with self.assertRaises(ValueError): summarize_rounds(row,3)
        row["rounds"].pop()
        with self.assertRaises(ValueError): summarize_rounds(row,4)


if __name__=="__main__":
    unittest.main()
