"""CPU checks of measured cost allocation, route portability and guards."""
from copy import deepcopy
import itertools
import math
import unittest

from m5_profiles import FIT, ARCH, Schedule
from profile_mlp import metal_budget, read_costs, choose_latency


def timing_fixture():
    return dict(schema="blood.m5.timings.v1",device="Local unit fixture",
                shader_sha256="a"*64,rows=16,shape=list(ARCH),passes=3,
                projection_ns={k:{c:[10000*i,10000*i+2,999999]for i,c in enumerate(FIT,1)}
                               for k in ("gate","down")})


class MetalMeasurements(unittest.TestCase):
    def test_interleaved_medians_and_invalid_samples(self):
        good=timing_fixture()
        self.assertEqual(read_costs(good)["gate","a"],10002)
        for bad in (dict(good,rows=1025),dict(good,schema="old"),
                    dict(good,passes=1),dict(good,shader_sha256=""),dict(good,shape=[52])):
            with self.assertRaises(ValueError):read_costs(bad)
        for bad in ([1],[3,0,9],[True,2,4],[2,math.nan,0],[math.inf,1,2],None):
            table=deepcopy(good)
            table["projection_ns"]["down"]["b"]=bad
            with self.assertRaises(ValueError):read_costs(table)
        del good["projection_ns"]["down"]["b"]
        with self.assertRaises(ValueError):read_costs(good)

    def test_prefill_mix_charges_dispatch_counts_and_preserves_raw_samples(self):
        from profile_mlp import workload
        verifying=timing_fixture()
        prompt=deepcopy(verifying)
        prompt["rows"]=256
        prompt["projection_ns"]["down"]["b"]=[1_000_000,1_100_000,29_000_000]
        mixed=workload([(2,prompt),(21,verifying)])
        self.assertEqual(mixed["rows"],848)
        measured=read_costs(mixed)
        self.assertEqual(measured["down","b"],2*1_100_000+21*read_costs(verifying)["down","b"])
        self.assertEqual(mixed["passes_by_size"][0]["measurement"],prompt)
        plan=metal_budget(13.5,mixed,2)
        self.assertEqual(plan["estimate"]["workload"],[dict(calls=2,rows=256),dict(calls=21,rows=16)])
        self.assertLessEqual(plan["tensor_bytes"],13_500_000_000)
        self.assertLessEqual(plan["mean_relative_error"],plan["estimate"]["reference_error"]*1.02+1e-13)

    def test_incompatible_profile_compositions_are_rejected(self):
        from profile_mlp import workload
        control=timing_fixture()
        other=dict(control,rows=128)
        for count in (0,-1,True,2.1,10**7):
            with self.assertRaises(ValueError):
                workload([(1,control),(count,other)])
        wrong=[control,dict(other,device="Other"),dict(other,fixture="generated-v1"),
               dict(other,shader_sha256="b"*64),dict(other,passes=2),{}]
        for t in wrong:
            with self.assertRaises(ValueError):workload([(2,control),(1,t)])
        built=workload([(1,control),(5,other)])
        for invalid in (dict(built,rows=30),dict(built,device=""),dict(built,passes_by_size=[]),
                        dict(built,passes_by_size=[None,dict()]),dict(built,shape=[])):
            with self.assertRaises(ValueError):read_costs(invalid)

    def test_fits_both_caps_and_bounds_discrete_optimum(self):
        layers=[
            [dict(bytes=1,error=.2,ns=3000),dict(bytes=2,error=.4,ns=1000),
             dict(bytes=3,error=.05,ns=9000)],
            [dict(bytes=1,error=.6,ns=2600),dict(bytes=2,error=.3,ns=1300),
             dict(bytes=3,error=.02,ns=7800)]]
        for space in (2,3,4,5,6):
            routes=list(itertools.product(*layers))
            feasible=[(sum(x["error"]for x in r),sum(x["ns"]for x in r))
                      for r in routes if sum(x["bytes"]for x in r)<=space]
            base=min(feasible)[0]
            for pct in (0,5,20,50,100):
                doc=choose_latency(layers,space,pct)
                e=doc["estimate"]
                limit=base*(1+pct/100)
                fastest=min(t for loss,t in feasible if loss<=limit)
                self.assertLessEqual(doc["mlp_bytes"],space)
                self.assertLessEqual(doc["mean_relative_error"]*2,limit)
                self.assertLessEqual(e["lower_bound_ns"],fastest+1e-6)
                self.assertGreaterEqual(e["mlp_ns"],fastest)
                self.assertLessEqual(e["mlp_ns"],e["reference_mlp_ns"])
        for invalid in (-1,True,math.nan,200):
            with self.assertRaises(ValueError):choose_latency(layers,3,invalid)
        layers[0][0]["ns"]=0
        with self.assertRaises(ValueError):choose_latency(layers,3,4)

    def test_plan_replays_fit_recipes_and_provenance(self):
        plan=metal_budget(13.5,timing_fixture(),5)
        model=Schedule._from_record(plan,None,"c"*64)
        self.assertEqual(len(model.route[0]),52)
        e=plan["estimate"]
        self.assertEqual(model.study["metal_profile_sha256"],e["profile_sha256"])
        self.assertLessEqual(plan["tensor_bytes"],13_500_000_000)
        self.assertLessEqual(plan["mean_relative_error"],e["reference_error"]*1.05)
        e["profile_sha256"]="short"
        with self.assertRaises(ValueError):Schedule._from_record(plan,None,"c"*64)


if __name__=="__main__":
    unittest.main()
