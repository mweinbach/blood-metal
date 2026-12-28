"""CPU-only conversion checks. Tensor plans use metadata and no weight payloads."""
from argparse import Namespace
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from build_mac import describe, source_signature
from m5_profiles import ARCH, BASE, FIT, ROUTES, Schedule, model_config, text_tensors, validate_text_tensors
from mac_pack import Tensor, plan


def fake_weights(draft=False, repack=False):
    return {name:Tensor(Path("unused"),0,shape,dtype)
            for name,(dtype,shape) in text_tensors(draft,repack).items()}


class MacPrecision(unittest.TestCase):
    def test_routes_fit_their_declared_budget_and_blood_loader(self):
        original = fake_weights()
        payloads = {}
        for name in BASE:
            s = Schedule(name)
            writer, work = plan(original, False, "bf16-"+name, FIT[s.base].group, True, s.policy)
            self.assertEqual(sum(len(parts) for _,parts,bits,_ in work if bits), 418)
            self.assertEqual(sum(1 for _,_,bits,_ in work if bits), 210)
            for key,parts,bits,group in work:
                if bits:
                    self.assertTrue(all(s.policy(x)==(bits,group) for x in parts),key)
            if s.study:
                self.assertEqual(s.study["payload_bytes"], writer.bytes)
            self.assertEqual(s.mixed, any(bits==3 for _,_,bits,_ in work))
            self.assertEqual(s.report(),Schedule(name).report())
            payloads[name] = writer.bytes
        self.assertLess(payloads["small"], payloads["compact"])
        self.assertLess(payloads["compact"], payloads["balanced"])
        self.assertLess(payloads["balanced"], payloads["precise"])
        self.assertLessEqual(abs(payloads["fast"]-payloads["balanced"]), 16<<20)

    def test_fit_under_live_mac_budgets(self):
        from score_mlp import M5_LOSSES, plan_budget
        table = json.loads(M5_LOSSES.read_text())
        self.assertEqual(table["revision"], json.loads(ROUTES.read_text())["revision"])
        self.assertEqual(len(table["columns"]), 25)
        self.assertEqual(table["samples"], 921)
        last = float("inf")
        for gb in (12.21, 13.05, 13.49, 13.96, 14.36, 15.45):
            with self.subTest(gb=gb):
                route = Schedule.from_budget(gb, dict(sha=table["revision"]))
                full, _ = plan(fake_weights(),False,"bf16-budget",128,True,route.policy)
                self.assertLessEqual(full.bytes, int(gb*1e9))
                self.assertEqual(full.bytes, route.study["payload_bytes"])
                self.assertLess(route.study["calibration_mse"], last)
                last = route.study["calibration_mse"]
        for b in (float("nan"),float("inf"),True,0,-1,12.2):
            with self.assertRaises(ValueError):
                Schedule.from_budget(b)
        with self.assertRaisesRegex(ValueError,"checkpoint"):
            Schedule.from_budget(13.05, dict(sha="different"))
        with tempfile.TemporaryDirectory() as temp:
            f = Path(temp)/"loss.json"
            for field, bad in [("shape",[]),("columns",["zz"]),("columns",["aa","aa"]),
                               ("fits",{}),("fixed", "e"),("errors",[[float("nan")]]*52)]:
                f.write_text(json.dumps(dict(table,**{field:bad})))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    plan_budget(14.36,f)


    def test_refit_plan_from_bf16_uses_exact_costs_and_format(self):
        from m5_profiles import fixed_payload
        _, h, f, _ = ARCH
        def fmt(count, bits, g):
            return dict(bits=bits, group=g, bytes=count*bits//8+count//g*4)
        gate, down = fmt(2*h*f,3,128), fmt(h*f,4,256)
        pair = dict(bytes=gate["bytes"]+down["bytes"], gate=gate, down=down, error=0.125)
        fixed = fixed_payload("a")
        mlp = 52*pair["bytes"]
        data = dict(schema="blood.mlp-plan.v1", choices=[pair]*52,
                    source="fixture", revision="test", samples=44,
                    calibration_sha256="e"*64, fixed_bytes=fixed, mlp_bytes=mlp,
                    tensor_bytes=mlp+fixed, mean_relative_error=0.125,
                    budget_gb=(fixed+mlp+1)/1e9)
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)/"allocation.json"
            dest.write_text(json.dumps(data))
            s = Schedule.from_plan(dest, dict(id="fixture", sha="test"))
            writer, _ = plan(fake_weights(), False, "m5-plan", 128, True, s.policy)
            self.assertEqual(s.policy("layers.25.self_attn.q_proj.weight"),(4,128))
            self.assertEqual(s.policy("layers.44.mlp.up_proj.weight"),(3,128))
            self.assertEqual(s.policy("layers.44.mlp.gate_up_proj.weight"),(3,128))
            self.assertEqual(s.policy("layers.6.mlp.down_proj.weight"),(4,256))
            self.assertTrue(s.mixed)
            self.assertEqual(s.report()["fit_revision"], "test")
            self.assertEqual(writer.bytes, data["tensor_bytes"])
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                Schedule.from_plan(dest, {"sha":"different"})
            for patch in (dict(revision="no"), dict(samples=True), dict(budget_gb=1),
                          dict(fixed_bytes=1), dict(tensor_bytes=1), dict(mlp_bytes=1),
                          dict(mean_relative_error=0.0), dict(choices=[]),
                          dict(choices=[dict(pair, gate=dict(gate, bytes=9))]*52),
                          dict(choices=[dict(pair, gate=dict(gate, group=32))]*52),
                          dict(choices=[dict(pair, error=float('nan'))]*52),
                          dict(choices=[dict(pair, down=dict(down, bits=True))]*52)):
                dest.write_text(json.dumps(dict(data, **patch)))
                with self.subTest(field=next(iter(patch))), self.assertRaises(ValueError):
                    Schedule.from_plan(dest, dict(id="fixture", sha="test"))


    def test_assistant_paths_quantize_the_same_36_matrices(self):
        def layout(repack):
            weights = fake_weights(True,repack)
            validate_text_tensors(weights,draft=True,repack=repack)
            writer, work = plan(weights,True,"repack" if repack else "bf16-m5-dflash",256,True)
            self.assertEqual(sum(len(xs) for _,xs,b,_ in work if b),36)
            return {k: v for k,v in writer.header.items() if k!="__metadata__"}
        self.assertEqual(layout(False),layout(True))

    def test_rejects_invalid_fragments_before_calibration(self):
        for draft in (False,True):
            with self.subTest(draft=draft):
                weights=fake_weights(draft)
                validate_text_tensors(weights,draft=draft)
                prefix="layers.0.self_attn."
                q,k=prefix+"q_proj.weight",prefix+"k_proj.weight"
                weights[q],weights[k]=weights[k],weights[q]
                with self.assertRaisesRegex(ValueError,"Expected layers.0.self_attn"):
                    validate_text_tensors(weights,draft=draft)
                weights=fake_weights(draft)
                weights.pop(k)
                with self.assertRaisesRegex(ValueError,"Missing"):
                    validate_text_tensors(weights,draft=draft)
                weights=fake_weights(draft)
                weights[q]=replace(weights[q],dtype="F16")
                with self.assertRaisesRegex(ValueError,"BF16"):
                    validate_text_tensors(weights,draft=draft)

    def test_provenance_unknown_projectors_and_map_corruption(self):
        with self.assertRaisesRegex(ValueError,"revision"):
            Schedule("balanced",{"sha":"other"})
        with self.assertRaises(ValueError):
            Schedule("undefined")
        for key in ["layers.52.mlp.down_proj.weight", "layers.0.mlp.unrecognized.weight"]:
            with self.assertRaises(ValueError):
                Schedule("balanced").policy(key)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"routes.json"
            for code in ("aaaa","a"*51+"?"):
                doc=json.loads(ROUTES.read_text())
                doc["profiles"]["balanced"]["gate"]=code
                path.write_text(json.dumps(doc))
                with self.assertRaises(ValueError):
                    Schedule("balanced",path=path)

    def test_original_checkpoint_and_reuse_signature(self):
        with tempfile.TemporaryDirectory() as temp:
            src=Path(temp)
            shape=("num_hidden_layers","hidden_size","intermediate_size","vocab_size")
            config={"text_config":dict(zip(shape,ARCH))}
            (src/"config.json").write_text(json.dumps(config))
            for file in ("tokenizer.json","tokenizer_config.json","data.safetensors"):
                (src/file).write_bytes(b"empty")
            self.assertEqual(model_config(src),{})
            a=source_signature(src,{})
            self.assertNotEqual(a,source_signature(src,{"sha":"abc"}))
            (src/"data.safetensors").write_bytes(b"updated shard")
            self.assertNotEqual(a,source_signature(src,{}))
            for key in ["quantization","quantization_config","blood_quantization"]:
                (src/"config.json").write_text(json.dumps({**config,key:{}}))
                with self.assertRaisesRegex(ValueError, "BF16"):
                    model_config(src)
            req=Namespace(source=src,destination=src/"generated",profile="balanced")
            with self.assertRaisesRegex(ValueError, "outside"):
                describe(req)
            req.destination=src/"tokenizer.json"
            with self.assertRaises(FileExistsError):
                describe(req)


if __name__ == "__main__":
    unittest.main()
