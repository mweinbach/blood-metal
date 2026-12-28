import copy
import hashlib
import unittest
from prefill_report import combine, summarize


def fixture(native=True, tile=128):
    warm = (24.0,26.0,41.0)
    row = dict(prompt=128, ids=[13], case="raw-128", device="M5",
               prompt_sha256=hashlib.sha256(b"A"+b" b"*127).hexdigest(),
               model="local", draft="assistant")
    if native:
        row.update(schema="blood.prefill.v1",tile=tile,
                   runs=[dict(first_ms=m,gpu_ms=m-1,encode_ms=.03,prompt=128,ids=[13])
                         for m in (487.0,*warm)])
    else:
        row.update(schema="mlx-vlm.prefill.v1",runs=[dict(first_ms=m*2,first_id=13)
                    for m in (87.0,*warm)])
    return row


class ComparePrefill(unittest.TestCase):
    def test_median_excludes_setup_and_uses_only_first_id(self):
        report=combine([("ref",[fixture(False)]),("new",[fixture(tile=64),fixture()])])
        ref,new,t128=report["rows"]
        self.assertEqual(new["variant"],"new/64")
        self.assertEqual(new["samples"],3)
        self.assertEqual(new["first_ms"],26)
        self.assertEqual(new["min_ms"],24)
        self.assertEqual(new["max_ms"],41)
        self.assertEqual(new["cold_ms"],487)
        self.assertAlmostEqual(new["gpu_tps"],5120)
        self.assertEqual(new["first_ratio"],2)
        self.assertTrue(t128["same_first_id"])
        self.assertIsNone(ref["gpu_tps"])

    def test_allow_comparing_distinct_precisions_without_implying_parity(self):
        other=fixture(False)
        for run in other["runs"]:
            run["first_id"]=44
        other["ids"]=[44]
        res=combine([("base",[fixture()]),("mlx",[other])])
        self.assertFalse(res["rows"][-1]["same_first_id"])

    def test_conditions_are_observed_without_dropping_slow_trials(self):
        row=fixture()
        row["runs"][0].update(thermal_start=4)
        row["runs"][1].update(thermal_start=1,thermal_end=2)
        row["runs"][3].update(thermal_start=2,thermal_end=3,low_power=True)
        summary=summarize(row)
        self.assertEqual(summary["thermal"],["nominal","fair","serious"])
        self.assertTrue(summary["low_power"])
        self.assertEqual(summary["samples"],3)
        self.assertEqual(summary["max_ms"],41.0)
        row["runs"][2]["thermal_start"]=9
        with self.assertRaisesRegex(ValueError,"thermal"):
            summarize(row)

    def test_paired_arbitrary_ids_and_mixed_lengths(self):
        def cohort(tag,*ids):
            q=fixture()
            q.update(comparison="attention",arm=tag,ids=list(ids),schedule="resident")
            for item in q["runs"]:item["ids"]=list(ids)
            return q
        a,b=cohort("A",13,21),cohort("B",13,24)
        rep=combine([("g",[a,b])])
        self.assertEqual(sorted(rep["experiments"]),["g/128/A","g/128/B"])
        self.assertTrue(rep["rows"][1]["same_first_id"])
        self.assertFalse(rep["rows"][1]["same_output"])
        self.assertEqual(rep["rows"][1]["first_difference"],2)
        self.assertEqual(rep["rows"][1]["shared_ids"],1)
        self.assertIsNone(rep["rows"][0]["first_difference"])
        self.assertTrue(rep["rows"][0]["same_output"])
        rep=combine([("g",[a,cohort("B",13)])])
        self.assertIsNone(rep["rows"][1]["same_output"])
        self.assertEqual(rep["rows"][1]["first_difference"],2)
        self.assertEqual(rep["rows"][1]["shared_ids"],1)
        with self.assertRaises(ValueError):summarize(dict(a,ids=[]))

    def test_mixed_runs_and_incomplete_sweeps_are_rejected(self):
        a=fixture()
        with self.assertRaises(ValueError):
            combine([("base",[a,a])])
        with self.assertRaises(ValueError):
            combine([("base",[a]),("base",[a])])
        for key,value in (("prompt_sha256","1"*64),("prompt",1024),("case","raw-256"),
                          ("runs",[]),("ids",[14])):
            with self.subTest(field=key),self.assertRaises(ValueError):
                summarize(dict(a,**{key:value}))
        for k,v in (("first_ms",float("inf")),("first_ms",0),("gpu_ms",30),("ids",[14])):
            x=copy.deepcopy(a)
            x["runs"][1][k]=v
            with self.subTest(key=k),self.assertRaises(ValueError):
                summarize(x)
        alt=fixture(False)
        with self.assertRaises(ValueError):
            combine([("base",[a]),("alt",[dict(alt,device="different")])])
        with self.assertRaises(ValueError):
            combine([("base",[a]),("alt",[dict(alt,case="different")])])

class PersonalPromptHeaders(unittest.TestCase):
    def test_identical_body_and_length_with_different_header_is_rejected(self):
        x=fixture()
        x.update(case="chat-0001",format="chat/2026-12-27/high")
        y=copy.deepcopy(x)
        y["format"]="chat/2026-12-27/low"
        with self.assertRaisesRegex(ValueError,"Different inputs"):
            combine([("A",[x]),("B",[y])])
        y["format"]=x["format"]
        self.assertEqual(len(combine([("A",[x]),("B",[y])])["rows"]),2)


class LookupVerification(unittest.TestCase):
    def test_only_a_complete_final_message_passes(self):
        from prefill_report import check_lookup
        from bench_prefill import evaluation_cases
        class Decoder:
            def token_to_id(self,key):
                return {"<|start|>":1,"<|message|>":2,"<|eot|>":3,"<|end_of_text|>":4}.get(key)
            def decode(self,ids,skip_special_tokens):
                assert not skip_special_tokens
                return "".join({5:"assistant to=user",6:"91527",7:"assistant",8:"?",9:" "}.get(i,"#") for i in ids)
        t=Decoder()
        answer=[1,5,2,9,6,3]
        self.assertTrue(check_lookup([1,7,2,8,3]+answer,t))
        for ids in (answer[:-1],[1,7,2,6,3],[1,5,2,8,4],[1,5,2,6,8,3],[],[1,5,4]):
            self.assertFalse(check_lookup(ids,t))
        case=fixture()
        case.update(case="chat-0001",ids=answer)
        for x in case["runs"]:x["ids"]=answer
        self.assertNotIn("correct_lookup",combine([("local",[case])],lookup_tokenizer=t)["rows"][0])
        case["prompt_sha256"]=hashlib.sha256(dict(evaluation_cases())["lookup-130"].encode()).hexdigest()
        timed=combine([("local",[case])],lookup_tokenizer=t)["rows"][0]
        self.assertTrue(timed["correct_lookup"])
        self.assertEqual(timed["lookup"],"lookup-130")


class ExportPrefillTiles(unittest.TestCase):
    def test_pair_svg_contains_aggregate_data_and_no_input_labels(self):
        from prefill_chart import paired_chart
        import xml.etree.ElementTree as xml
        a=fixture(tile=64)
        a.update(arm="A",case="chat-0001",schedule="resident",comparison="attention",options=[])
        for run in a["runs"]:
            ns=int(run["gpu_ms"]*1e6)
            run["ingest"]=[dict(start=0,end=64,terminal=False,builds=0,hits=2,gpu_ns=ns//2,elapsed_ns=ns),
                           dict(start=64,end=128,terminal=True,builds=0,hits=2,gpu_ns=ns//2,elapsed_ns=ns)]
        b=copy.deepcopy(a)
        b.update(arm="B",options=["--tile-prefill"],ids=[14,15])
        for run in b["runs"]:run["ids"]=[14,15]
        exp=[("personal&<tag>",[a,b])]
        result=combine(exp,1)
        out=paired_chart(result)
        xml.fromstring(out)
        for text in ("Speed across the prompt","Tiled prefill","Outputs differ at generated position 1","5,120 tok/s","[64, 128)"):
            self.assertIn(text,out)
        for forbidden in ("personal","chat-0001",a["prompt_sha256"],"javascript","<script"):
            self.assertNotIn(forbidden,out)
        for incomplete in (combine(exp),combine([("local",[a])],1)):
            with self.assertRaises(ValueError):paired_chart(incomplete)
        with self.assertRaises(ValueError):paired_chart(result,"absent")
        result["experiments"]["personal&<tag>/64/B"]["options"].append("--extra")
        with self.assertRaises(ValueError):paired_chart(result)

    def test_grouping_uses_whole_timed_passes_and_a_short_tail(self):
        from prefill_report import regions
        row=fixture(tile=50)
        row.update(arm="B",case="chat-0001",prompt=120)
        for run,ms in zip(row["runs"],((450,35,1),(2,5,16),(7,1,17),(5,15,20))):
            run.update(prompt=120,ingest=[
                dict(start=j*50,end=min(120,(j+1)*50),terminal=(j==2),gpu_ns=t*10**6,
                     elapsed_ns=t*10**6,hits=2,builds=0) for j,t in enumerate(ms)])
        report=combine([("time",[row])],2)
        first,last=report["rows"][0]["regions"]
        self.assertEqual(first,dict(start=0,end_exclusive=100,samples=3,tiles=2,
                                    terminal=False,median_gpu_ms=8,gpu_tps=12500))
        self.assertTrue(last["terminal"])
        self.assertEqual(last["end_exclusive"],120)
        self.assertAlmostEqual(last["gpu_tps"],20e3/17)
        self.assertEqual(len(regions(row,8)),1)
        self.assertEqual(report["rows"][0]["variant"],"time/50/B")
        for value in (0,-1,True):
            with self.assertRaises(ValueError):
                regions(row,value)
        for missing in [fixture(False),fixture()]:
            with self.assertRaisesRegex(ValueError,"--trace-prefill"):
                combine([("missing",[missing])],1)
        row["runs"][-1]["ingest"][1]["gpu_ns"]-=1
        with self.assertRaisesRegex(ValueError,"counter"):
            regions(row,1)

    def test_long_form_has_setup_measured_and_both_terminal_positions(self):
        import io,csv
        from prefill_report import export_tiles
        data=fixture(native=True,tile=64)
        data.update(arm="A",schedule="resident")
        for x in data["runs"]:
            ns=round(x["gpu_ms"]*1e6)
            x["ingest"]=[dict(start=0,end=64,terminal=False,hits=1,builds=0,gpu_ns=ns//2,elapsed_ns=ns),
                         dict(start=64,end=128,terminal=True,hits=0,builds=1,gpu_ns=ns-ns//2,elapsed_ns=ns)]
        b=io.StringIO()
        export_tiles([("path1",[data])],b)
        out=list(csv.DictReader(io.StringIO(b.getvalue())))
        self.assertEqual(len(out),8)
        self.assertEqual([item["warmup"] for item in out],list("11000000"))
        self.assertEqual([item["terminal"] for item in out],list("01010101"))
        self.assertEqual(out[4]["variant"],"path1/A")
        self.assertEqual(out[-1]["end_exclusive"],"128")
        self.assertNotIn("ids",out[0])
        self.assertNotIn(data["prompt_sha256"],b.getvalue())
        del data["runs"][0]["ingest"]
        with self.assertRaisesRegex(ValueError,"--trace-prefill"):
            export_tiles([("coord",[data])],io.StringIO())
