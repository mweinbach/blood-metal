#!/usr/bin/env python3
"""Compute activation statistics and teacher-forced quality on the local Mac.

Use the original BF16 language model as the teacher. All corpora are authored
fixtures. No training examples, prompts or completions are sent to a service.
"""
import argparse
import dataclasses
import hashlib
import json
import math
import os
import tempfile
import zlib
from pathlib import Path
import time

os.environ.update(TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tile_mac import is_fragment, unpack_codes, unscale16, ROW_MAJOR
from tokenizers import Tokenizer
from mlx_vlm.models.muse_glimmer.config import TextConfig
from mlx_vlm.models.muse_glimmer.language import LanguageModel

from mac_pack import BASE, index

# One sample per independent context. Do not calibrate on the held-out samples.
CALIBRATION = [
    "A darkroom lets a photographer adjust exposure by choosing the aperture and shutter time. "
    "When the opening in the lens is small, distant objects and the foreground both appear sharp. "
    "Tripods minimize the motion of a camera during long exposures and a timer reduces vibration. "
    "Shooting on a clear winter morning can require compensating for a light meter's reading of snow.",
    "def group_by_key(records, fields):\n    result = {}\n    for row in records:\n"
    "        key = tuple(row[col] for col in fields)\n        result.setdefault(key, []).append(row)\n"
    "    return result\n\n# Keep insertion order and support duplicate keys.\n"
    "assert group_by_key([{'n': 3}, {'n': 3}], ['n']) == {(3,): [{'n': 3}, {'n': 3}]}\n"
    "for name, value in sorted(result.items()):\n    print(f'{name}: {value!r}')\n",
    "A delivery driver arrives at 11:15 with 36 parcels. Each stop takes three minutes plus a minute "
    "to drive to the next stop. There are 12 stops in the first neighborhood. "
    "After these stops the driver takes fifteen minutes for lunch. What time does lunch end? "
    "The first twelve deliveries take 36 minutes, plus 11 minutes between stops. "
    "Lunch starts at 12:02 and ends at 12:17.",
    'The event stream produces JSON objects with a timestamp, sequence number and metric name. '
    'For example, {"host":"local","time":42.8,"event":"sample","values":[2,3,5,8,13],"ok":true}.\n'
    'Parse each message. Reconstruct missing sequence numbers and preserve unknown fields. '
    'Rows can arrive late. Deduplicate identical sequence numbers before summing the values. '
    'Use a bounded rolling queue to cap peak memory at high rates.',
    "Le musée ouvre à dix heures et ferme avant la tombée de la nuit. Rendez-vous près du pont. "
    "Los trenes llegan al andén número dos, donde esperan los viajeros. Wie spät ist es? "
    "今日は新しい本を読みました。街の小さな喫茶店で友達に会いました。你好，世界。"
    "دعنا نكتب فقرة عن أشجار الحدائق في الربيع. नमस्ते दुनिया! "
    "Кошка тихо сидела у окна. 서로 다른 언어로 같은 질문을 할 수 있어요.",
    "The path to the observatory began next to a faded red mailbox. The map showed three turns and "
    "a steep climb. Karla laced up the boots her brother had bought in November. \"Ready?\" she said. "
    "No one replied. A passing dog barked and a streetlight flickered on the corner. She checked her "
    "watch, pulled a folded sheet of paper from her pocket, and started to walk.",
    "A binary search compares the target key with an element near the middle of the remaining range. "
    "If the key is smaller, the algorithm discards entries to the right of the midpoint. "
    "In a sorted array, each comparison approximately halves the number of possible matches. "
    "A list of one million items takes roughly twenty comparisons to search. "
    "Even when the item is absent, the algorithm can return a valid insertion index.",
    "Consider a sequence of squares 1, 4, 9, 16, 25. Differences form the odd numbers, because "
    "(n+1)^2 - n^2 = 2n+1. Draw a square with side n. Put another row of n blocks beside it, "
    "a column of n blocks on top and one final block at the corner. The new shape has area "
    "n*n+n+n+1, which equals (n+1)*(n+1). This is a geometric argument.",
    "fn scan(values: &[u32]) -> Vec<u32> {\n    let mut sum = 0;\n    values.iter().map(|&v| {\n"
    "        sum += v;\n        sum\n    }).collect()\n}\n\n"
    "SELECT region, COUNT(*) AS jobs, MAX(elapsed_ms) AS slowest\nFROM samples\n"
    "WHERE elapsed_ms >= 10 AND status = 'ok'\nGROUP BY region\nORDER BY jobs DESC;\n"
    "The function returns prefix sums in their original order.",
    "Question: How can a saucepan keep its contents hot after leaving the stove?\n"
    "Answer: The metal holds some heat, and a lid limits the amount of warm water vapor that leaves "
    "the pan. Placing the pan on a heatproof trivet reduces heat conduction into the counter. "
    "Air around the pan still carries energy away. Over time the food cools toward room temperature."
]
HELDOUT = {
    "biology": "The green parts of leaves use sunlight to turn water and carbon dioxide into sugars. "
               "This process releases oxygen. As daylight shortens in the autumn, the green pigment "
               "breaks down and other colors become visible, including the yellows of carotenoids.",
    "planning": "Tomorrow we will meet the design team at the station. The first train leaves at "
                "eight and the second leaves at eight thirty. Our appointment starts at nine fifteen. "
                "Please bring a sketchbook and a pencil, along with a copy of the revised timetable.",
    "logic": "Three boxes contain only red marbles, only blue marbles, and a mixture. Every label is "
             "incorrect. Draw one marble from the box marked mixed. If it is blue, that box must "
             "contain only blue marbles. It follows that the box labeled red must be mixed.",
    "rust": "pub fn gcd(mut a: u64, mut b: u64) -> u64 {\n    while b != 0 {\n"
            "        let r = a % b;\n        a = b;\n        b = r;\n    }\n    a\n}\n"
            "#[test]\nfn factors() {\n    assert_eq!(gcd(48, 18), 6);\n}\n",
    "python": "from dataclasses import dataclass\n\n@dataclass(frozen=True)\nclass Point:\n"
              "    x: float\n    y: float\n\n    def distance(self, other):\n"
              "        return ((self.x - other.x)**2 + (self.y - other.y)**2)**0.5\n",
    "math": "The area of a circle is πr². If its radius doubles, the new area is π(2r)², "
            "which equals 4πr². The circumference doubles because it is proportional to the radius. "
            "The ratio of area to circumference changes by a factor of two.",
    "translation": "En arrivant à la gare, il a cherché le quai du prochain train. "
                   "La città si svegliò presto e le strade si riempirono di gente. "
                   "図書館は公園の隣にあります。図書カードを持ってきてください。",
    "records": '{"items":[{"product":"copper","count":4,"unit":"kg"},'
               '{"product":"glass","count":8,"unit":"kg"},{"product":"paper","count":12,"unit":"kg"}],'
               '"ordered_by":"store"}\n',
    "explain": "Why does sound travel more slowly than light? Light is an electromagnetic wave. "
               "Sound travels through a material as particles transfer energy to their neighbors. "
               "During a storm, you see a flash of lightning before hearing the thunder.",
    "navigation": "Start on Pine Avenue and walk north for three blocks. Turn right at the bakery. "
                  "Follow the trail along the edge of the canal until you see a stone bridge. "
                  "The visitor center is on the far side of the bridge, across from a bicycle shop.",
}


def read_model(source):
    cfg = json.loads((source/"config.json").read_text())
    cls = TextConfig
    keys = {field.name for field in dataclasses.fields(cls)}
    params = cls(**{k: v for k, v in cfg["text_config"].items() if k in keys})
    model = LanguageModel(params)
    weights = {}
    for p in sorted(source.glob('*.safetensors')):
        for k, v in mx.load(str(p)).items():
            if "vision" in k or "projector" in k:
                continue
            for name in ("model.language_model.", "language_model.model."):
                if k.startswith(name):
                    k = "model." + k[len(name):]
                    break
            if k.startswith("language_model."):
                k = k.removeprefix("language_model.")
            weights[k] = v
    if cfg.get("quantization"):
        nn.quantize(model, group_size=cfg["quantization"]["group_size"], bits=cfg["quantization"]["bits"],
                    class_predicate=lambda path, mod: path+".scales" in weights)
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    return model


def load_packed(base, source):
    """Independent unpack for numerical evaluation only. Uses MLX-supported subgroups."""
    model = read_model(base)
    tensors = index(source)
    cfg = json.loads((source/"blood.json").read_text())
    for name in list(tensors):
        if not name.endswith(".weight") or tensors[name].dtype != "U32":
            continue
        key = name.removesuffix(".weight")
        rows, words = tensors[name].shape
        affine = tensors[key+".affine"]
        path = "model."+key if key != "lm_head" else key
        if "qkvg_proj" in path:
            parts = [(path.replace("qkvg_proj",k+"_proj"),n) for k,n in (("q",4096),("k",256),("v",256),("gate",4096))]
        elif "gate_up_proj" in path:
            parts = [(path.replace("gate_up_proj",k+"_proj"),rows//2) for k in ("gate","up")]
        else:
            parts = [(path, rows)]
        data, meta = tensors[name].read(), affine.read()
        start = 0
        for part, n in parts:
            mod = model
            for field in part.split("."):
                mod = mod[int(field)] if field.isdecimal() else getattr(mod,field)
            if not hasattr(mod,"bits"):
                raise ValueError(part)
            dim = mod.weight.shape[-1] * (32//mod.bits)
            bits = words*32//dim
            group = dim//meta.shape[-1]
            ml_group = min(group,128)
            mod.bits, mod.group_size = bits, ml_group
            wpart,mapped=data[start:start+n],meta[start:start+n]
            if is_fragment(cfg.get("layout",ROW_MAJOR),key,bits):
                wpart,mapped=unpack_codes(wpart,bits,cfg.get("layout",ROW_MAJOR)),unscale16(mapped)
            sb = mapped.view("<u2").reshape(n,-1,2)
            mod.weight = mx.array(wpart)
            mod.scales = mx.array(np.repeat(sb[:,:,0],group//ml_group, axis=1)).view(mx.bfloat16)
            mod.biases = mx.array(np.repeat(sb[:,:,1],group//ml_group, axis=1)).view(mx.bfloat16)
            mx.eval(mod.weight, mod.scales, mod.biases)
            start += n
        if start != rows:
            raise ValueError(f"Missing rows in {name}")
    for k, t in tensors.items():
        if t.dtype == "BF16":
            mod = model.model
            for field in k.removesuffix(".weight").split("."):
                mod = mod[int(field)] if field.isdecimal() else getattr(mod,field)
            mod.weight = mx.array(t.read()).view(mx.bfloat16)
            mx.eval(mod.weight)
    return model


class Probe(nn.Module):
    def __init__(self, layer, name, stats, block=0):
        super().__init__()
        self.layer = layer
        self.name = name
        self.stats = stats
        self.block = block

    def __call__(self, x):
        # Save moments only. A block contains consecutive input channels of
        # one affine group, shared by all output rows. No prompt is recorded.
        value = x.astype(mx.float32)
        if self.block:
            d = self.block
            if x.shape[-1] % d:
                raise ValueError(f"{self.name} input channels are not divisible by {d}")
            cols = value.reshape(-1, x.shape[-1] // d, d).transpose(1, 0, 2)
            value = cols.transpose(0, 2, 1) @ cols
        else:
            value = mx.sum(mx.square(value), axis=(0, 1))
        self.stats[self.name] = self.stats.get(self.name, 0) + value
        return self.layer(x)


def calibrate(model, tokenizer, path, block=0):
    path.parent.mkdir(parents=True,exist_ok=True)
    stats = {}
    # A conversion can collect energy, 128- and 256-channel moments on a
    # single BF16 load. Restore the original callable after each traversal,
    # including failed calibration. Otherwise probes accumulate every pass.
    import contextlib
    with contextlib.ExitStack() as restore:
        for i, layer in enumerate(model.model.layers):
            for obj, part, proj in (
                (layer.self_attn, "self_attn", "q_proj"),
                (layer.self_attn, "self_attn", "o_proj"),
                (layer.mlp, "mlp", "gate_proj"),
                (layer.mlp, "mlp", "down_proj"),
            ):
                key = f"layers.{i}.{part}.{proj}.weight"
                restore.callback(setattr, obj, proj, getattr(obj,proj))
                setattr(obj, proj, Probe(getattr(obj,proj),key,stats,block))
        restore.callback(setattr, model, "lm_head", model.lm_head)
        model.lm_head = Probe(model.lm_head, "lm_head.weight", stats,block)
        tokens = 0
        for i, case in enumerate(CALIBRATION):
            ids = [200000]+tokenizer.encode(case, add_special_tokens=False).ids
            inputs = mx.array([ids])
            out = model(inputs, logits_to_keep=1)
            mx.eval(out.logits, *stats.values())
            tokens += len(ids)
            print(f"calibration {i+1}/{len(CALIBRATION)} {tokens} tokens, {len(stats)} probes",flush=True)
    if len(stats) != 4*52+1:
        raise ValueError("Missing projection inputs")
    if block:
        # Do not duplicate a GB of statistics during serialization. Retain
        # only independent correlation blocks for model-specific packing.
        import tempfile
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=".moments-") as d:
            work = Path(d)
            for k, v in stats.items():
                cov = np.array(v / tokens)
                if not np.isfinite(cov).all() or np.any(np.diagonal(cov, axis1=-2, axis2=-1) < 0):
                    raise ValueError(f"Invalid covariance in {k}")
                np.save(work / f"{k}.npy", cov)
            info=dict(block=block,tokens=tokens,kind="input_second_moment",
                      matrices=sorted(stats),corpus=hashlib.sha256(
                          json.dumps(CALIBRATION).encode()).hexdigest())
            (work/"index.json").write_text(json.dumps(info,indent=2)+"\n")
            if path.exists():
                raise FileExistsError(path)
            work.rename(path)
        print(f"saved {block}-channel statistics in {path}", flush=True)
        return
    energy = {k: np.array(v/tokens) for k,v in stats.items()}
    if any((not np.all(np.isfinite(v))) or np.sum(v) <= 0 for v in energy.values()):
        raise ValueError("Non-finite or empty calibration")
    np.savez(path, **energy, tokens=np.array(tokens))


def evaluate(model, tokenizer, model_path, output, teacher, save_teacher, suite="short"):
    n_tokens = total_nll = total_kl = top1 = 0
    results = {}
    output.parent.mkdir(exist_ok=True,parents=True)
    if save_teacher:
        teacher.mkdir(exist_ok=True,parents=True)
    if suite=="expanded":
        from test_corpus import validation_texts
        fixtures=dict(validation_texts())
    else:
        fixtures=HELDOUT
    digest=hashlib.sha256(json.dumps(fixtures,sort_keys=True).encode()).hexdigest()
    for label, text in fixtures.items():
        ids = [200000]+tokenizer.encode(text,add_special_tokens=False).ids
        inputs = mx.array([ids[:-1]])
        logits = model(inputs).logits[0].astype(mx.float32)
        logp = mx.log_softmax(logits,axis=-1) if hasattr(mx,"log_softmax") else logits-mx.logsumexp(logits,axis=-1,keepdims=True)
        nll = -mx.take_along_axis(logp,mx.array(ids[1:])[:,None],axis=-1).sum()
        mx.eval(nll,logp)
        if not bool(mx.all(mx.isfinite(logp)).item()):
            raise ValueError("Non-finite log probabilities")
        stored = teacher/(label+".npz")
        if save_teacher:
            np.savez(stored, ids=np.array(ids), logp=np.array(logp))
            ref=logp
        else:
            with np.load(stored,allow_pickle=False) as z:
                if z["ids"].tolist()!=ids:
                    raise ValueError("Mismatched teacher tokenization")
                ref=mx.array(z["logp"])
        kl = mx.sum(mx.exp(ref)*(ref-logp)).item()
        agreed = mx.sum(mx.argmax(ref, axis=-1)==mx.argmax(logp,axis=-1)).item()
        count = len(ids)-1
        results[label] = dict(tokens=count,nll=nll.item()/count,kl=kl/count,top1=agreed/count)
        n_tokens += count
        total_nll += nll.item()
        total_kl += kl
        top1 += agreed
        print(label,results[label],flush=True)
    result=dict(model=model_path.name, teacher=teacher.name, tokens=n_tokens, nll=total_nll/n_tokens,
                perplexity=math.exp(total_nll/n_tokens), kl=total_kl/n_tokens,
                top1=top1/n_tokens, suite=suite, fixtures_sha256=digest, cases=results)
    # Attach a score only to the exact conversion that produced it. The
    # chart's CRC checks inexpensive library refreshes; saved comparisons
    # also verify the SHA-256 digest and resident checkpoint byte count.
    meta=model_path/"blood.json"
    if meta.is_file():
        raw=meta.read_bytes()
        result.update(manifest_sha256=hashlib.sha256(raw).hexdigest(),manifest_crc32=zlib.crc32(raw),
                      file_bytes=json.loads(raw)["file_bytes"])
    serialized=json.dumps(result,indent=2,allow_nan=False)+"\n"
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent,prefix=".teacher-eval-") as tmp:
        current=Path(tmp)/"score.json"
        current.write_text(serialized)
        current.replace(output)
    print(json.dumps({k:v for k,v in result.items() if k!="cases"}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("--base",type=Path,default=BASE/"models"/"target")
    p.add_argument("--teacher",type=Path,default=BASE/"results"/"bf16-probs")
    p.add_argument("--save-teacher",action="store_true")
    p.add_argument("--suite",choices=("short","expanded"),default="short")
    p.add_argument("--calibrate",type=Path)
    p.add_argument("--covariance",type=int,choices=(32,64,128,256),default=0,
                   help="write block input second moments per projection into --calibrate directory")
    p.add_argument("--calibrate-only",action="store_true",help="collect calibration moments without loading teacher logits")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    if (args.covariance or args.calibrate_only) and not args.calibrate:
        p.error("Pass --calibrate to specify where to store the statistics")
    if args.calibrate_only and args.save_teacher:
        p.error("--calibrate-only cannot save teacher predictions")
    if args.save_teacher and (args.model/"blood.json").is_file():
        p.error("Use the original BF16 checkpoint for the teacher")
    if args.suite=="expanded":
        if args.teacher==BASE/"results"/"bf16-probs":
            args.teacher=BASE/"results"/"bf16-expanded"
        if not args.output:
            args.output=BASE/"results"/f"expanded-{args.model.name}.json"
    start=time.monotonic()
    model=load_packed(args.base,args.model) if (args.model/"blood.json").is_file() else read_model(args.model)
    tokenizer=Tokenizer.from_file(str(args.model/"tokenizer.json"))
    print("Loaded",round(time.monotonic()-start,2),mx.device_info()["device_name"],flush=True)
    if not args.calibrate_only:
        evaluate(model,tokenizer,args.model,args.output or (BASE/"results"/f"quality-{args.model.name}.json"),
             args.teacher,args.save_teacher,args.suite)
    if args.calibrate:
        calibrate(model,tokenizer,args.calibrate,args.covariance)


if __name__=="__main__":
    main()
