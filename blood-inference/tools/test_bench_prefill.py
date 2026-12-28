import unittest

import bench_prefill as bm


def run(first=2_000_000,gpu=1_000_000,**kwargs):
    stats=dict(prompt=128,reused=0,tokenizer_hits=0,encoded_ns=10_000,first_ns=first,
               gpu_prefill_ns=gpu,tokens=1,peak_device_bytes=14_000_000_000,
               plan_builds=0,plan_hits=1)
    stats.update(kwargs)
    return bm.sample(dict(stats=stats,ids=[1004]),128)


class PromptIngestion(unittest.TestCase):
    def test_drop_first_and_separate_rates(self):
        result=bm.result([run(200_000_000),run(),run(4_000_000,3_000_000)])
        self.assertEqual(result["prompt"],128)
        self.assertEqual(result["cold_first_ms"],200)
        self.assertEqual(result["first_ms"],3)
        self.assertEqual(result["gpu_tps"],64_000)
        self.assertAlmostEqual(result["wall_tps"],128_000/3)
        self.assertEqual(result["encode_ms"],0.01)
        self.assertEqual(result["warm_samples"],2)

    def test_reject_hits_and_invalid_counters(self):
        for patch in (dict(prompt=127),dict(tokens=2),dict(reused=1),dict(tokenizer_hits=1),
                      dict(gpu=0),dict(first=0),dict(encoded_ns=2_000_001)):
            with self.subTest(patch):
                with self.assertRaises(ValueError):
                    run(**patch)

    def test_sample_attaches_conditions_and_checks_gpu_rows(self):
        q=run(thermal_start=1,thermal_end=3,low_power=True,recommended_bytes=32_000_000_000)
        self.assertEqual(q["thermal_start"],1)
        self.assertEqual(q["thermal_end"],3)
        self.assertTrue(q["low_power"])
        self.assertEqual(q["recommended_gb"],32)
        for bad in (dict(prefilled=127),dict(thermal_start=5),dict(thermal_end=-1),
                    dict(recommended_bytes=-1),dict(low_power="false")):
            with self.subTest(bad),self.assertRaises(ValueError):
                run(**bad)

    def test_extra_flags_cannot_relabel_a_trial(self):
        bm.validate_options(["--fuse-mlp","--tile-prefill"])
        for args in (["--tile","32"],["--repeat"],["--draft"],["--stage-weights"],
                     ["--tile-prefill","--tile-prefill"],["--raw"],["--prompt-list"]):
            with self.subTest(args),self.assertRaises(ValueError):
                bm.validate_options(args)

    def test_suppress_incoherent_repeat(self):
        with self.assertRaises(ValueError):
            bm.result([run()])
        with self.assertRaisesRegex(ValueError,"greedy|Greedy"):
            bm.result([run(),dict(run(),ids=[10])])
        with self.assertRaisesRegex(ValueError,"same size"):
            bm.result([run(),dict(run(),prompt=127)])


class InterleavedPrefill(unittest.TestCase):
    @staticmethod
    def entries():
        for i in range(6):
            n=128 if i%2==0 else 256
            yield dict(iteration=i,device="test",block=16,model_load_ns=1000000,tokenizer_ns=100,
                stats=dict(prompt=n,reused=0,tokenizer_hits=0,encoded_ns=17000,
                     gpu_prefill_ns=1_000_000,tokens=1,first_ns=(i+1)*1_000_000,
                     peak_device_bytes=14_000_000_000,plan_builds=int(i<2),plan_hits=1),
                ids=[n+1])

    def test_split_resident_uses_independent_setup_samples(self):
        prompts=[("raw-128","A"+" b"*127),("raw-256","B"+" c"*255)]
        args=(prompts,2,256,dict(draft="d"),True)
        a,b=bm.split_runs(list(self.entries()),*args)
        self.assertEqual((a["first_ms"],b["first_ms"]),(4,5))
        self.assertEqual([t["prompt"] for t in a["runs"]],[128]*3)
        self.assertEqual([t["prompt"] for t in b["runs"]],[256]*3)
        self.assertTrue(a["first_request"] and not b["first_request"])
        self.assertNotIn(prompts[0][1],str(a))
        for change in (dict(iteration=42),dict(block=0),dict(device="different"),dict(ids=[84])):
            x=list(self.entries())
            x[3].update(change)
            with self.assertRaises(ValueError):list(bm.split_runs(x,*args))
        x=list(self.entries())
        x[-1]["stats"]["reused"]=8
        with self.assertRaisesRegex(ValueError,"cache"):
            list(bm.split_runs(x,*args))

    def test_resident_separates_formats_and_reverses_tile_order(self):
        x=[("raw-17","a"),("raw-32","b"),("code","x"),("unicode","q")]
        groups=list(bm.request_batches(x,[256,128],True))
        self.assertEqual(groups,[(256,x[:2]),(128,x[1::-1]),(256,x[2:]),(128,x[:1:-1])])
        cases=list(bm.request_batches(x,[256,128],False))
        self.assertEqual(len(cases),8)
        self.assertEqual(cases[2],(128,[x[1]]))




class PairedPrefill(unittest.TestCase):
    checks=dict(options=[],draft="draft")
    prompts=[("raw-128","A"+" b"*127),("raw-256","A"+" b"*255)]

    def native(self):
        for rec in InterleavedPrefill.entries():
            i=rec["iteration"]
            t,j=divmod(i,2)
            for k in (0,1):
                b=bool((t+j+k)%2)
                stats=dict(rec["stats"],gpu_prefill_ns=800000 if b else 1000000)
                yield dict(rec,stats=stats,trial=t,iteration=i*2+k,arm="B" if b else "A",
                           tile=256,fused_gate=False,prefill_tiled=b)

    def pairs(self,rows):
        return list(bm.experimental_pairs(rows,self.prompts,2,256,self.checks,True,"attention"))

    def test_pairs_are_demultiplexed_before_discarding_both_setups(self):
        rows=self.pairs(list(self.native()))
        a,b,c,d=rows
        self.assertEqual([x["arm"] for x in rows],["A","B","A","B"])
        self.assertEqual([r["first_ms"] for r in b["runs"]],[1,3,5])
        self.assertEqual([r["first_ms"] for r in d["runs"]],[2,4,6])
        self.assertEqual(b["options"],["--tile-prefill"])
        self.assertEqual(b["pair_gpu"]["faster"],2)
        self.assertEqual(b["pair_gpu"]["median"],1.25)
        self.assertEqual(b["pair_wall"]["median"],1.0)
        self.assertTrue(all(r["paired_ids"] for r in rows))
        self.assertTrue(a["first_request"] and not b["first_request"])

    def test_incomplete_mislabeled_or_cached_pairs_are_rejected(self):
        for patch in [dict(trial=42),dict(arm="B"),dict(fused_gate=True),dict(prefill_tiled=True),dict(tile=128)]:
            items=list(self.native())
            items[0].update(patch)
            with self.subTest(row=patch),self.assertRaises(ValueError):
                self.pairs(items)
        with self.assertRaises(ValueError):self.pairs(list(self.native())[:-1])
        items=list(self.native())
        items[1]["stats"]["reused"]=128
        with self.assertRaisesRegex(ValueError,"cache"):self.pairs(items)
        for flag,kind in [("--fuse-mlp","gate"),("--tile-prefill","attention"),("--strict","gate")]:
            with self.assertRaises(ValueError):bm.validate_options([flag],kind)

    def test_alternate_may_have_stable_but_different_late_predictions(self):
        src=list(self.native())
        for x in src:
            x["ids"]=[*x["ids"],1 if x["arm"]=="A" else 2]
            x["stats"]["tokens"]=2
        rows=self.pairs(src)
        self.assertTrue(all(r["pair_first"] and not r["paired_ids"] for r in rows))

if __name__=="__main__":
    unittest.main()

class NativeProgress(unittest.TestCase):
    def test_large_json_can_cross_chunks_and_multiple_rows_share_a_read(self):
        import sys
        script="""import json
print(json.dumps({'row':0,'generated':'🌳'*50000},ensure_ascii=False),flush=True)
print('{"row":1}\\n{"row":2}',flush=True)
"""
        seen=[]
        out=bm.resident_records([sys.executable,"-c",script],
                                timeout=8,notify=lambda i,item:seen.append((i,item["row"])))
        self.assertEqual(seen,[(1,0),(2,1),(3,2)])
        self.assertEqual(len(out[0]["generated"]),50000)

    def test_timeout_incomplete_record_errors_and_nonzero_exit_cannot_enter_medians(self):
        import subprocess,sys
        def read(script,seconds=2):
            return bm.resident_records([sys.executable,"-c",script],timeout=seconds)
        with self.assertRaises(ValueError):read("print('bad record')")
        with self.assertRaises(ValueError):read("print('{}',end='')")
        with self.assertRaises(ValueError):read("print('[]')")
        with self.assertRaises(RuntimeError):read("import sys;sys.exit(2)")
        with self.assertRaises(subprocess.TimeoutExpired):read("import time;time.sleep(5)",0.1)
        with self.assertRaises(ValueError):read("",-1)


class CustomInputs(unittest.TestCase):
    def plan(self,values,**changes):
        from types import SimpleNamespace
        import json,tempfile
        with tempfile.TemporaryDirectory() as folder:
            file=bm.Path(folder)/"sensitive.json"
            file.write_text(json.dumps(values))
            settings=dict(prompts=file,raw_prompts=False,effort="low",sizes=None,
                          budget=1,capacity=1024,cases=[],repeats=1,pair=None,resident=True)
            settings.update(changes)
            return bm.inputs(SimpleNamespace(**settings))

    def test_user_inputs_have_no_synthetic_lengths_and_keep_utf8_whitespace(self):
        values=["one", "  \nα 🧬 \u0000 \t", "one"]
        batch=self.plan(values)
        self.assertEqual(batch,list(zip(["chat-0001","chat-0002","chat-0003"],values)))
        self.assertFalse(bm.is_raw(batch[0][0]))
        self.assertEqual(self.plan(values,raw_prompts=True)[0],("plain-0001","one"))
        mix=self.plan(values,raw_prompts=True,sizes=[31,65],cases=["code"])
        (t,raw),(t2,chat)=list(bm.request_batches(mix,[32],True))
        self.assertEqual((t,t2),(32,32))
        self.assertEqual([k for k,_ in raw],["raw-31","raw-65","plain-0001","plain-0002","plain-0003"])
        self.assertEqual(chat[0][0],"code")
        self.assertEqual(bm.format_key("plain-0002","2026-12-27","high"),"raw")
        self.assertEqual(bm.format_key("chat-0001","2026-12-27","xhigh"),"chat/2026-12-27/xhigh")

    def test_invalid_entries_do_not_echo_text(self):
        for values in ["example",[],{"example":"abc"},["example","  "],["example",3],["example","\ud800"]]:
            with self.subTest(value=values),self.assertRaises(ValueError) as issue:
                self.plan(values)
            self.assertNotIn("example",str(issue.exception))

    def test_limits_include_warmup_and_paired_arms(self):
        self.assertEqual(len(self.plan(["a"]*250,pair="gate")),250)
        with self.assertRaisesRegex(ValueError,"1000"):
            self.plan(["a"]*251,pair="attention")
        self.assertEqual(len(self.plan(["a"]*251,pair="attention",resident=False)),251)
        with self.assertRaisesRegex(ValueError,"budget"):
            self.plan(["a"],sizes=[1024])
        with self.assertRaisesRegex(ValueError,"distinct"):
            self.plan(["a"],sizes=[33,33])


class TileSampling(unittest.TestCase):
    @staticmethod
    def example():
        return [dict(start=0,end=256,gpu_ns=445000000,elapsed_ns=510000000,builds=1,hits=0,terminal=False),
                dict(start=256,end=289,gpu_ns=58000000,elapsed_ns=151000000,builds=1,hits=0,terminal=True)]

    def test_sample_optional_timeline(self):
        trace=self.example()
        stats=dict(prompt=289,reused=0,tokenizer_hits=0,encoded_ns=10_000,first_ns=661000000,
                   gpu_prefill_ns=503000000,tokens=1,peak_device_bytes=14_000_000_000,
                   plan_builds=2,plan_hits=0)
        sample=bm.sample(dict(stats=stats,ids=[202],ingest=trace,tile=256),289)
        self.assertEqual(sample["ingest"],trace)
        self.assertEqual(sample["gpu_ms"],503)
        self.assertNotIn("ingest",bm.sample(dict(stats=stats,ids=[202],ingest=[],tile=256),289))

    def test_reject_incomplete_steps_or_changed_time_counters(self):
        for patch in (dict(start=255),dict(end=288),dict(gpu_ns=50000000),dict(terminal=False),
                      dict(terminal=1),dict(builds=-1),dict(hits=0.2),dict(elapsed_ns=0),dict(gpu_ns=False)):
            parts=self.example()
            parts[1].update(patch)
            with self.subTest(patch=patch),self.assertRaises(ValueError):
                bm.verify_tiles(parts,289,256,503000000)
        with self.assertRaises(ValueError):
            bm.verify_tiles(self.example()[:1],289,256,503000000)


class LongLookup(unittest.TestCase):
    def test_one_known_answer_per_fixture_and_distinct_filler(self):
        cases=dict(bm.evaluation_cases())
        for n in [130,580,1810,5760]:
            text=cases[f"lookup-{n}"]
            self.assertEqual(text.count("Record MISTY-ALDER has key 91527."),1)
            self.assertEqual(text.count(" has key "),n)
            self.assertEqual(text.count("91527."),1)
        self.assertIn("code",cases)
        self.assertIn("unicode",cases)
