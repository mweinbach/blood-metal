"""Graph export invariants and CPU tools for adding Metal operations."""
from copy import deepcopy
import unittest

import graph_ops as ops


class ProjectionTests(unittest.TestCase):
    def test_projection_report_requires_verified_results(self):
        import bench_projection as qp
        control=qp.spec("tile:128:32:16:1")
        line="tile threads=128 rows=8 tile=16x32 parts=1 ns=334.2 min_ns=301 GB/s=345.6 matched=256"
        self.assertEqual(qp.parse_results(line,control,[],256)[0]["ns"],334.2)
        for bad in ["",line.replace("256","255"),line.replace("16x32","16x64"),
                    line.replace("tile ","tile2 "),line.replace("334.2","inf")]:
            with self.assertRaises(ValueError):qp.parse_results(bad,control,[],256)

    def test_fused_gate_probes_require_fully_comparable_inputs(self):
        from types import SimpleNamespace
        import bench_projection as q
        from tile_mac import LANES,LAYOUT
        spec=q.spec("blood_swiglu3_lanes_stream_32:64:32:32:1")
        ref=q.spec("blood_prefill3_lanes_stream_32:64:32:32:1")
        cfg=SimpleNamespace(swiglu=True,variant=[spec],kind="gate",bits=3,group=128)
        self.assertTrue(q.validate_swiglu(cfg,ref,LANES,False))
        for wrong in [dict(bits=4),dict(group=32),dict(kind="down"),dict(swiglu=False),
                      dict(variant=[q.spec("blood_swiglu3_lanes_32:64:32:16:1")])]:
            x=SimpleNamespace(**{**vars(cfg),**wrong})
            with self.assertRaises(ValueError):q.validate_swiglu(x,ref,LANES,False)
        for base,layout,fake in ((spec,LANES,False),(ref,LAYOUT,False),(ref,LANES,True)):
            with self.assertRaises(ValueError):q.validate_swiglu(cfg,base,layout,fake)

    def test_shapes_match_decode_and_prompt_programs(self):
        import bench_projection as m
        from tile_mac import LANES,LAYOUT
        self.assertEqual(m.control(3,LANES,16,39936,6656,128),
                         ("blood_fragment3_lanes_stream",64,32,16,1))
        self.assertEqual(m.control(4,LAYOUT,16,6656,19968,256),
                         ("blood_fragment4_quad256",128,32,16,4))
        self.assertEqual(m.control(4,LANES,128,8704,6656,128),
                         ("blood_prefill4_stream_32",64,32,32,1))
        self.assertEqual(m.control(4,LANES,128,8704,6656,32),
                         ("blood_prefill4_16",32,16,32,1))
        self.assertEqual(m.control(3,LANES,33,39936,6656,64),
                         ("blood_prefill3_lanes_stream_32",64,32,32,1))
        self.assertEqual(m.control(3,LAYOUT,901,39936,6656,128),
                         ("blood_prefill3_stream_32",64,32,32,1))
        shape="blood_fragment4_k4:128:32:16:4"
        self.assertEqual(m.spec(shape),("blood_fragment4_k4",128,32,16,4))
        for text in ["entry:80:32:16:1","f:128:16:16:8","x::128:32:16:1","!entry:128:32:16:4"]:
            with self.assertRaises(ValueError):m.spec(text)

class DecodeComparison(unittest.TestCase):
    def test_prompt_cases_span_partial_tiles_once(self):
        import compare_decode as compare
        rows=list(compare.boundary_fixtures([15,16,17,33,16,65]))
        self.assertEqual([r[0] for r in rows],["raw-15","raw-16","raw-17","raw-33","raw-65"])
        self.assertEqual([len(r[1].split()) for r in rows],[15,16,17,33,65])
        self.assertEqual([len(s.split()) for _,s in compare.boundary_fixtures([16385,32767,131072])],
                         [16385,32767,131072])
        for value in (0,131073,-4):
            with self.assertRaises(ValueError):list(compare.boundary_fixtures([value]))

    def test_long_and_batched_inputs_use_files_even_when_argv_is_short(self):
        import compare_decode as compare
        import json, tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            for texts,force in ((["P"*65536],False),(["x"*50,"b"],False),
                                (["A𐐀"*16384],False),(["a\0b"],False),(["k"],True)):
                path,opts=compare.prompt_source(tmp,texts,force)
                self.assertEqual(opts,["--prompt-list"])
                self.assertTrue(Path(path).is_absolute())
                self.assertEqual(json.loads(Path(path).read_text()),texts)
            self.assertEqual(compare.prompt_source(tmp,["a"]),("a",[]))
            with self.assertRaises(ValueError):compare.prompt_source(tmp,[])


class GraphTools(unittest.TestCase):
    def setUp(self):
        self.specs = [
            dict(name="score", signature=["Affine", "Read", "Write"], words=1, threads=64, control=True),
            dict(name="accumulate", signature=["ReadWrite"], words=0, threads=32, control=False),
            dict(name="read_back", signature=["Read", "Write"], words=0, threads=32, control=False),
        ]
        def view(slot, access, physical=0, offset=0, size=64):
            return dict(slot=slot, access=access, metal_slot=physical, metal_count=1, offset=offset, bytes=size)

        def op(idx, kernel, count, inputs, deps, order):
            return dict(id=idx, kernel=kernel, layer=0, stage="fixture", threads=64 if not idx else 32,
                        grid=[1, 1], weight_bytes=512 if not idx else 0, gpu_ns=None,
                        bindings=inputs, dependencies=deps, order_after=order, buffer_count=count,
                        constants=[16] if not idx else [], constants_slot=None if idx else count)

        matrix = dict(source=1, layout="affine", metal_slot=0, metal_count=2, first_row=0,
                      shape=[1, 16, 64], matrix="sample.query", parent_rows=32,
                      weight_offset=64, affine_offset=576)
        self.plan = {
            "schema": "blood.decode.v1",
            "slots": [dict(id=i, label=f"slot {i}", bytes=64, external=i == 0) for i in range(3)],
            "ops": [
                op(0, "score", 4, [matrix, view(0, "read", 2), view(1, "write", 3)], [], []),
                op(1, "read_back", 2, [view(1, "read"), view(2, "write", 1)], [0], []),
                op(2, "accumulate", 1, [view(1, "read-write", size=32)], [0], [1]),
                op(3, "accumulate", 1, [view(1, "read-write", offset=32, size=32)], [0], [1]),
                op(4, "read_back", 2, [view(1, "read"), view(2, "write", 1)], [2, 3], [1]),
            ],
        }

    def test_fusion_uses_full_unique_data_ranges_not_reuse_hazards(self):
        # score has two physical planes. An exact fold must retain both
        # plus its packed words and controlled session binding.
        plan=deepcopy(self.plan)
        self.assertEqual(ops.fusion_sites(plan,self.specs),[])
        plan["ops"]=plan["ops"][:2]
        site,=ops.fusion_sites(plan,self.specs)
        self.assertEqual(site["producer"],0)
        self.assertEqual(site["binding_bytes"],128)
        self.assertEqual(site["metal_slots"],5)
        self.assertTrue(site["fits_direct"])
        self.assertEqual(site["parameters"],["a_0:affine","a_1:read","b_1:write"])
        self.assertTrue(site["control"])
        blood,metal=ops.fusion_boilerplate(site,"score_finish")
        self.assertIn("signature:[.Affine,.Read,.Write]",blood)
        self.assertIn("control:true",blood)
        self.assertIn("a_0_pairs [[buffer(1)]]",metal)
        self.assertIn("b_1 [[buffer(3)]]",metal)
        self.assertEqual(len(ops.fusion_groups([site,site])),1)
        self.assertEqual(ops.fusion_groups([site,site])[0]["binding_bytes"],256)
        self.assertIsNone(ops.fusion_groups([site])[0]["pair_counter_ms"])
        for k in ("consumer slice","external","different layer","renumber"):
            x=deepcopy(plan)
            edge=x["ops"][1]
            if k=="external":
                x["slots"][1]["external"]=True
            elif k=="different layer":
                edge["layer"]=1
            elif k=="consumer slice":
                edge["bindings"][0]["bytes"]=32
            else:
                edge["dependencies"]=[]
                with self.assertRaisesRegex(ValueError,"dependencies"):
                    ops.fusion_sites(x,self.specs)
                continue
            self.assertEqual(ops.fusion_sites(x,self.specs),[])
        site["fits_direct"]=False
        with self.assertRaisesRegex(ValueError,"slots"):
            ops.fusion_boilerplate(site,"invalid_direct")

    def test_fusion_candidate_times_do_not_require_or_infer_replay(self):
        plan=deepcopy(self.plan)
        plan["ops"]=plan["ops"][:2]
        plan["ops"][0]["gpu_ns"]=500
        plan["ops"][1]["gpu_ns"]=750
        site,=ops.fusion_sites(plan,self.specs)
        self.assertEqual(site["pair_counter_ms"],.00125)
        another=deepcopy(site)
        another["kernels"][0]="score4"
        self.assertEqual(len(ops.fusion_groups([site,another])),2)
        # Reusing a temporary as input and output cannot erase its preceding producer.
        mix=plan["ops"][1]
        mix.update(kernel="accumulate",bindings=[mix["bindings"][0]],buffer_count=1)
        mix["bindings"][0]["access"]="read-write"
        self.assertEqual(ops.fusion_sites(plan,self.specs),[])

    def test_views_and_scratch_reuse(self):
        self.assertEqual(ops.verify(self.plan, self.specs), 5)

    def test_paths_distinguish_scratch_order_and_real_fanout(self):
        p=self.plan
        self.assertIsNone(ops.critical_path(p)["cost_ns"])
        self.assertEqual(ops.critical_path(p)["depth"],4)
        p["replay_ns"]=100
        for row,ns in zip(p["ops"],[10,1,10,8,5]):row["gpu_ns"]=ns
        live=ops.critical_path(p)
        self.assertEqual(live["path"],[0,1,2,4])
        self.assertEqual(live["cost_ns"],26)
        sequence=ops.critical_path(p,False)
        self.assertEqual(sequence["path"],[0,2,4])
        self.assertEqual(sequence["cost_ns"],25)
        dot=ops.graph_dot(p,1,1)
        self.assertIn('n1 -> n2 [style=dashed',dot)
        self.assertNotIn("n1 -> n2",ops.graph_dot(p,1,1,False))
        self.assertIn('n0 -> n1 [style=solid',dot)
        self.assertNotIn(" -> ",ops.graph_dot(p,1,0))
        with self.assertRaisesRegex(ValueError,"index"):
            ops.graph_dot(p,-1)
        with self.assertRaisesRegex(ValueError,"radius"):
            ops.graph_dot(p,1,-1)
        p["ops"][1]["order_after"]=[4]
        with self.assertRaisesRegex(ValueError,"dispatch order"):ops.critical_path(p)

    def test_ingest_excludes_prior_and_uses_uninstrumented_replay(self):
        p=deepcopy(self.plan)
        p.update(name="Glimmer prefill",rows=128,prior_tokens=4096,capacity=8192,context_rows=0,
                 replay_ns=100_000_000,counter_hz=24_000_000,scratch_bytes=12,state_bytes=34)
        for op in p["ops"]:
            op["gpu_ns"]=10_000_000
        q=deepcopy(p)
        q["replay_ns"]=156_000_000
        q["ops"][0]["gpu_ns"]=50_000_000
        k=deepcopy(p)
        k["rows"]=32
        new=deepcopy(p)
        new["ops"][0]["grid"][0]=2
        series=ops.prompt_series([p,q,k,new],"kernel")
        self.assertEqual([r["rows"] for r in series],[32,128,128])
        sample=next(r for r in series if r["samples"]==2)
        self.assertEqual(sample["replay_tps"],1000)
        self.assertEqual(sample["replay_ns"],128_000_000)
        self.assertEqual(sample["groups"][0]["label"],"score")
        self.assertEqual(sample["groups"][0]["ns_per_token"],30_000_000/128)
        self.assertAlmostEqual(sample["groups"][0]["share"],(1/5+5/9)/2)
        for patch in (dict(prior_tokens=8100),dict(rows=0),dict(name="DFlash round"),
                      dict(replay_ns=None,counter_hz=None)):
            with self.assertRaises(ValueError):ops.prompt_series([dict(p,**patch)])

    def test_bad_plans(self):
        for op, key, value in [(0, "constants_slot", 3), (1, "dependencies", []), (1, "grid", [0, 1]),
                               (2, "order_after", []), (3, "threads", 64), (4, "dependencies", [3])]:
            with self.subTest(op=op, key=key), self.assertRaises(ValueError):
                plan = deepcopy(self.plan)
                plan["ops"][op][key] = value
                ops.verify(plan, self.specs)
        for field, value in [(0, {"metal_count": 1}), (1, {"bytes": 65}), (1, {"metal_slot": 1}),
                             (0, {"affine_offset": 64}), (0, {"first_row": 31}),
                             (2, {"access": "read"}), (2, {"bytes": 63})]:
            with self.subTest(field=field, mutation=value), self.assertRaises(ValueError):
                plan = deepcopy(self.plan)
                plan["ops"][0]["bindings"][field].update(value)
                ops.verify(plan, self.specs)

    def test_delta_aligns_distinct_calls_and_keeps_null_times(self):
        source=deepcopy(self.plan)
        source.update(name="verify", rows=16, prior_tokens=1004, context_rows=16, capacity=8192,
                      state_bytes=192, scratch_bytes=256, counter_hz=None,replay_ns=None)
        alt=deepcopy(source)
        alt.update(replay_ns=7000, counter_hz=1000000, scratch_bytes=512)
        for k,op in enumerate(alt["ops"]):
            op["gpu_ns"]=800+k
            if op["kernel"]=="read_back":
                op["stage"]="Reduction"
        for d in (source,alt):
            ops.verify(d,self.specs)
        report=ops.compare_graphs(source,alt)
        self.assertFalse(report["measured"])
        self.assertIsNone(report["metrics"]["replay_ns"]["delta"])
        self.assertEqual(report["metrics"]["scratch_bytes"]["delta"],256)
        self.assertEqual(report["metrics"]["calls"]["delta"],0)
        data={x["name"]:x for x in report["groups"]}
        self.assertEqual(data["Reduction"]["calls"],dict(before=0,after=2,delta=2))
        self.assertNotIn("ns",data["Reduction"])
        source.update(replay_ns=10000, counter_hz=1000000)
        for item in source["ops"]:
            item["gpu_ns"]=1100
        d=ops.compare_graphs(source,alt,"kernel")
        self.assertTrue(d["measured"])
        self.assertEqual(d["metrics"]["replay_ns"]["delta"],-3000)
        self.assertEqual(d["metrics"]["serialized_ns"]["delta"],4010-5500)
        self.assertEqual(sum(x["ns"]["delta"] for x in d["groups"]),4010-5500)
        self.assertFalse(ops.compare_graphs(alt,source,"layer",False)["measured"])
        for k,v in (("rows",15),("name","target"),("capacity",4096),("context_rows",15),
                    ("prior_tokens",1003),("counter_hz",100),("replay_ns",0),("replay_ns",True)):
            with self.subTest(field=k), self.assertRaises(ValueError):
                ops.compare_graphs(source,dict(alt,**{k:v}))
        for v in (None,-1,float("inf"),True):
            broken=deepcopy(alt)
            broken["ops"][0]["gpu_ns"]=v
            with self.assertRaises(ValueError):
                ops.compare_graphs(source,broken)


    def test_scaffold(self):
        blood, metal = ops.scaffold("test_op", ["w:affine", "x:read:float", "out:write:uint"], 3, 256, True)
        self.assertIn("signature:[.Affine,.Read,.Write]", blood)
        self.assertIn("words:3,threads:256,control:true", blood)
        self.assertIn("device const float *x [[buffer(2)]]", metal)
        self.assertIn("device uint *out [[buffer(3)]]", metal)
        self.assertIn("constant uint *p [[buffer(4)]]", metal)
        self.assertIn("constant uint *ctrl [[buffer(7)]]", metal)
        for broken in (["missing"], ["x:read"], ["x:read", "x:write"], ["p:write"],
                       ["w:affine", "w_codes:write"], ["x:read:char4", "y:write"],
                       ["w:affine", "v:affine", "u:affine", "out:write"]):
            with self.subTest(fields=broken), self.assertRaises(ValueError):
                ops.scaffold("test_op", broken, 1, 128, False)


if __name__ == "__main__":
    unittest.main()
