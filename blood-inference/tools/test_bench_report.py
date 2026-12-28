"""Counter checks for interleaved decoding, paired precision and ID parity."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bench_report import aggregate,attach_quality,code_hash,publish,summarize
from measure_blood import schedule, verify_mode


def fixture(n=2):
    rows=[]
    for rep,label,model,w in schedule(["b","p"],[0,1,16],["code","poem"],n):
        size={"b":50,"p":53}[model]
        time=10 ** 9 * (1 if label=="code" else 3)
        stats=dict(first_ns=10**8,visible_ns=20**8,decode_ns=time//(2 if w else 1),
                   gpu_prefill_ns=10**7,reused=0,count=6,accepted=3 if w else 0,proposed=15 if w else 0,
                   rounds=1 if w else 0,peak_device=100)
        ids= [0,1,2,3,4,10 if model=="p" else 5]
        rows.append(dict(backend="blood",stats=stats,token_ids=ids,id_hash=code_hash(ids),block=w,
                    rounds=[dict(width=16,accepted=3)] if w else [],target=model,
                    draft="assistant" if w else None,target_manifest=model*64,draft_manifest="a"*64 if w else "",
                    prompt_tokens=20,prompt_hash=hashlib.sha256(label.encode()).hexdigest(),case=label,repeat=rep,
                    wall_ns=time+10**9,tokens=len(ids),date="2026-12-27",device="Apple",os="27",options=[],
                    cli_sha256="c"*64,shader_sha256="d"*64,token_budget=6,
                    header=dict(weights=size+(10 if w else 0),load_ns=10**7,tokenizer_ns=10**7)))
    return rows


class NativeComparison(unittest.TestCase):
    def test_hidden_folders_wrong_roles_and_partial_files(self):
        from lab_compare import require_pack
        with TemporaryDirectory() as d:
            base=Path(d)
            root=base/"local α"
            root.mkdir()
            (root/"blood.json").write_text(json.dumps(dict(network="glimmer1.5",file_bytes=12)))
            (root/"model.safetensors").write_bytes(bytes(12))
            expected=hashlib.sha256((root/"blood.json").read_bytes()).hexdigest()
            self.assertEqual(require_pack(base,root.name,"glimmer1.5"),expected)
            for name in ("","..","previous/../local α","a/b",".hidden","/tmp/out","a\nb"):
                with self.assertRaises(ValueError):require_pack(base,name,"glimmer1.5")
            with self.assertRaises(ValueError):require_pack(base,root.name,"dflash2")
            (root/"model.safetensors").write_bytes(bytes(5))
            with self.assertRaises(ValueError):require_pack(base,root.name,"glimmer1.5")

    def test_changed_ids_do_not_erase_paired_chart(self):
        from lab_compare import publish_session
        with TemporaryDirectory() as d:
            root=Path(d)
            series=fixture(1)
            for name,n in [("b",50),("p",53),("assistant",10)]:
                folder=root/"models"/name
                folder.mkdir(parents=True)
                path=folder/"blood.json"
                info=dict(file_bytes=n,packed_bytes=n,source_bytes=90,conversion="unit")
                path.write_text(json.dumps(info))
                signature=hashlib.sha256(path.read_bytes()).hexdigest()
                for row in series:
                    if row["target"]==name:row["target_manifest"]=signature
                    if row["draft"]==name:row["draft_manifest"]=signature
            published=root/"results"/"lab-latest.json"
            candidates=publish_session(root,root/"session-a",series)
            self.assertEqual(len(candidates),2)
            previous=published.read_bytes()
            meta=json.loads(previous)
            self.assertEqual(meta["first"]["cohort"],meta["second"]["cohort"])
            self.assertEqual(meta["first"]["samples"],2)
            self.assertNotIn("token_ids",previous.decode())
            self.assertFalse((root/"results"/"timing-b.json").exists())
            with self.assertRaises(ValueError):publish_session(root,root/"session-b",series[:-1])
            trial=next(x for x in series if x["block"]==16)
            trial["token_ids"][-1]+=1
            trial["id_hash"]=code_hash(trial["token_ids"])
            with self.assertRaises(ValueError):publish_session(root,root/"session-diff",series)
            self.assertFalse(json.loads((root/"session-diff"/"report.json").read_text())["exact"])
            self.assertEqual(previous,published.read_bytes())

class WeightedCounters(unittest.TestCase):
    def test_work_per_second_never_averages_rates(self):
        doc=summarize(fixture())
        slow,auto,fixed=doc["models"][0]["measurements"]
        self.assertEqual(slow["decode_tps"],2.5)
        self.assertEqual(fixed["decode_tps"],5)
        self.assertEqual(fixed["speedup"],2)
        self.assertEqual(auto["tokens_per_round"],4)
        self.assertEqual(auto["accepted_ratio"],.2)
        self.assertTrue(doc["exact"])
        self.assertNotIn("token_ids",json.dumps(doc))

    def test_only_within_target_comparisons_define_parity(self):
        rows=fixture()
        q=rows[-1]
        q["token_ids"][4]+=1
        q["id_hash"]=code_hash(q["token_ids"])
        if q["block"]==0:
            with self.assertRaisesRegex(ValueError,"Greedy replay"):
                summarize(rows)
        else:
            report=summarize(rows)
            self.assertFalse(report["exact"])
            self.assertEqual(report["models"][1]["measurements"][2]["mismatches"][0]["first_difference"],4)

    def test_branch_comparison_keeps_linear_controls(self):
        rows=fixture()
        policy=dict(rows=7,margin=1500)
        for w in (0,1,8):
            self.assertEqual(verify_mode(w,policy),[])
        self.assertEqual(verify_mode(16,policy),["--branch-rows","7","--branch-margin","1500"])
        for row in rows:
            row["tile_policy"]=dict(policy)
            if row["block"]==16:
                row["stats"].update(path_rounds=1,forks=1,diversions=1,alternate_matches=2)
        self.assertEqual(summarize(rows)["run"]["tile_policy"],policy)
        rows[-1]["tile_policy"]["margin"]=1250
        with self.assertRaisesRegex(ValueError,"different fork policies"):
            summarize(rows)
        for row in rows: row["tile_policy"]={"rows":9,"margin":1500}
        with self.assertRaisesRegex(ValueError,"Invalid fork policy"):
            summarize(rows)

    def test_consistency_checks(self):
        rows=fixture()
        for source in ([],rows[:-1],rows[1:],rows+[rows[0]]):
            with self.assertRaises(ValueError):summarize(source)
        for key in ["shader_sha256","device","date","target_manifest","prompt_hash","id_hash"]:
            with self.subTest(field=key):
                original=deepcopy(rows)
                original[0][key]="edited"
                with self.assertRaises(ValueError):summarize(original)
        for key in ("decode_ns","reused","count"):
            with self.subTest(counter=key):
                original=deepcopy(rows)
                original[0]["stats"][key]=1 if key=="reused" else 0
                with self.assertRaises(ValueError):summarize(original)

    def test_reports_are_bound_to_the_measured_conversion(self):
        report=summarize(fixture())
        with TemporaryDirectory() as d:
            root=Path(d)
            for name,n in [("b",50),("p",53),("assistant",10)]:
                folder=root/"models"/name
                folder.mkdir(parents=True)
                path=folder/"blood.json"
                info=dict(file_bytes=n,packed_bytes=n,source_bytes=90,conversion="unit")
                path.write_text(json.dumps(info))
                signature=hashlib.sha256(path.read_bytes()).hexdigest()
                if name=="assistant":report["draft_manifest"]=signature
                else:
                    next(p for p in report["models"] if p["model"]==name)["manifest"]=signature
            attach_quality(report,root)
            publish(root/"results"/"chart.json",report)
            self.assertTrue(json.loads((root/"results"/"chart.json").read_text())["exact"])
            (root/"models"/"p"/"blood.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"rebuilt"):
                attach_quality(report,root)

    def test_only_matches_quality_from_same_conversion(self):
        import zlib
        report=summarize(fixture())
        report["assistant"]=None
        report["models"]=[p for p in report["models"] if p["model"]=="b"]
        model=report["models"][0]
        with TemporaryDirectory() as d:
            root=Path(d)
            folder=root/"models"/"b"
            folder.mkdir(parents=True)
            raw=json.dumps(dict(file_bytes=50,packed_bytes=50,source_bytes=90,conversion="unit")).encode()
            (folder/"blood.json").write_bytes(raw)
            score=root/"results"/"expanded-b.json"
            score.parent.mkdir()
            model["manifest"]=hashlib.sha256(raw).hexdigest()
            rec=dict(model="b",suite="expanded",teacher="bf16-expanded",fixtures_sha256="a"*64,
                     tokens=20,kl=.02,top1=.95,perplexity=4)
            ix=dict(manifest_sha256=model["manifest"],manifest_crc32=zlib.crc32(raw),file_bytes=50)
            for key in [None,*ix]:
                fields={} if key is None else {**ix,key:0}
                score.write_text(json.dumps({**rec,**fields}))
                with self.assertRaisesRegex(ValueError,"identity"):
                    attach_quality(report,root)
            score.write_text(json.dumps({**rec,**ix}))
            attach_quality(report,root)
            self.assertEqual(model["quality"]["top1"],.95)
            score.unlink()
            attach_quality(report,root)
            self.assertNotIn("quality",model)


    def test_order_rotates_both_modes_and_models(self):
        items=list(schedule(["b","p"],[0,1,16],["code","prose"],2))
        self.assertEqual(len(items),24)
        self.assertEqual(len(set(items)),24)
        self.assertEqual([i[2:] for i in items[:4]],[("b",0),("b",1),("b",16),("p",16)])
        self.assertEqual(items[12][1:],("prose","p",16))


if __name__=="__main__":
    unittest.main()
