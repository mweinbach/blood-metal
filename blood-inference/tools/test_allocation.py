import unittest
from itertools import product

from score_mlp import allocate,pareto
from mix_packs import select_matrix


class CalibrationRecords(unittest.TestCase):
    def example(self):
        from m5_profiles import text_tensors
        record = dict(round_weights=True,trials=8,iterations=5,damp=.02,samples=100,
                      refinement=dict(method="greedy-quadratic-v2",samples=100,index_sha256="2"*64,
                                      block=128,mix=.62,limit=24,pair_steps=3),
                      matrices={name:dict(bits=4,group=128) for name,(_,shape) in text_tensors().items()
                                if len(shape)==2})
        return dict(quantizer=record)

    def test_width_is_not_sufficient_evidence_of_the_loss(self):
        from score_mlp import fit_codes, projection_proof
        original=self.example()
        routes=fit_codes(original,100)
        self.assertEqual(routes,dict(base="a",gate="a"*52,down="a"*52))
        original["quantizer"]["refinement"]["mix"]=.50
        self.assertEqual(projection_proof([original],100),[None])
        for field,value in [("round_weights",False), ("trials",6), ("order",{}), ("samples",101)]:
            other=self.example()
            other["quantizer"][field]=value
            self.assertEqual(projection_proof([other],100),[None])
        pack=self.example()
        pack["quantizer"]["matrices"].pop("layers.4.mlp.up_proj.weight")
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            fit_codes(pack,100)

    def test_publish_validates_the_scored_candidate_and_non_mlp(self):
        from m5_profiles import fixed_payload
        from score_mlp import export_losses,fit_codes,mac_cost
        table=fit_codes(self.example(),100)
        count=6656*19968
        gate=dict(bits=4,group=128,bytes=mac_cost("a",2*count),candidate=0)
        down=dict(bits=4,group=128,bytes=mac_cost("a",count),candidate=0)
        row=dict(gate=gate,down=down,bytes=gate["bytes"]+down["bytes"],error=.1)
        data=dict(schema="blood.mlp-scores.v1",layers=[[row] for _ in range(52)],fixed_bytes=fixed_payload("a"),
                  source="teacher",revision="revision",calibration_sha256="4"*64,samples=100,
                  candidates=["ignored-filename"],recipes=[table])
        published=export_losses(data)
        self.assertEqual(published["columns"],["aa"])
        self.assertNotIn("ignored-filename",str(published))
        for bad in ([None],[dict(table,base="b")],[dict(table,down="b"*52)]):
            with self.assertRaises(ValueError):export_losses(dict(data,recipes=bad))
        for i in [-1,1,False]:
            gate["candidate"]=i
            with self.assertRaises(ValueError):export_losses(data)

class PrecisionAllocation(unittest.TestCase):
    def test_integer_allocation_matches_exhaustive(self):
        # The best local gain/byte decision on the first layer does not
        # necessarily yield the best checkpoint for a fixed byte allowance.
        grid=[
            [(7,11),(9,6),(10,5)],
            [(7,18),(10,11),(11,7)],
            [(7,10),(14,6),(10,4),(13,5)],
        ]
        options=[[dict(bytes=n,error=e) for n,e in layer] for layer in grid]
        for budget in range(21,38):
            reference=min((sum(v)/3,sum(w)) for w,v in map(lambda p:zip(*p),product(*grid))
                          if sum(w)<=budget)
            opt=allocate(options,budget)
            self.assertEqual((opt['mean_relative_error'],opt['mlp_bytes']),reference)
            self.assertEqual(len(opt['choices']),3)
        with self.assertRaises(ValueError):
            allocate(options,18)
        for value in (-1,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                allocate([[dict(bytes=1,error=value)]],2)

    def test_one_decodable_layout_for_all_selected_matrices(self):
        from mix_packs import selected_layout
        from tile_mac import LAYOUT, MIXED, LANES, ROW_MAJOR
        docs = [dict(layout=item) for item in (LAYOUT,MIXED,LANES)]
        for sources,layout in [(set(),LAYOUT), ({1},MIXED), ({2},LANES)]:
            self.assertEqual(selected_layout(docs,sources), layout)
        for sources in ({0}, {0,1}, {1,2}):
            with self.assertRaises(ValueError):
                selected_layout(docs,sources)
        with self.assertRaises(ValueError):
            selected_layout([dict(layout=ROW_MAJOR)],set())
        docs[1]["quantizer"] = dict(order=dict(digest="changed"))
        with self.assertRaisesRegex(ValueError,"channel order"):
            selected_layout(docs,{1})

    def test_fused_matrices_and_scales_choose_the_same_source(self):
        plan=dict(candidates=["precise","compact"],choices=[dict(gate=dict(candidate=1),down=dict(candidate=0))])
        for field in ("weight","affine"):
            self.assertEqual(select_matrix("layers.0.mlp.gate_up_proj."+field,plan),1)
            self.assertEqual(select_matrix("layers.0.mlp.down_proj."+field,plan),0)
            self.assertEqual(select_matrix("layers.0.self_attn.o_proj."+field,plan),0)
        for ix in (True,-1,2,0.5):
            plan["choices"][0]["gate"]["candidate"]=ix
            with self.assertRaises(ValueError):
                select_matrix("layers.0.mlp.gate_up_proj.affine",plan)
