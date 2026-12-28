"""Precision allocation and Metal fit recipes. No MLX or GPU needed to inspect.

Each layer assigns the gate/up pair together and the down projection separately.
A policy changes stored bytes and fit work only. Runtime decoding always uses the
group and bit width resolved from each weight and its matching affine plane.
"""
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re


@dataclass(frozen=True)
class Fit:
    bits: int
    group: int
    covariance: int
    mix: float
    moves: int
    pair_steps: int = 3

    @property
    def key(self):
        return f"q{self.bits}_g{self.group}"


# These settings include the BF16 projection rounding in the objective.
FIT = {
    "a": Fit(4, 128, 128, 0.62, 24),
    "b": Fit(4, 256, 256, 0.50, 34),
    "c": Fit(3, 64, 128, 0.50, 24),
    "d": Fit(4, 64, 128, 0.50, 16),
    "e": Fit(3, 128, 128, 0.55, 30),
}
BASE = {"balanced": "a", "compact": "a", "small": "a", "fast": "b", "precise": "d"}
ROUTES = Path(__file__).with_name("m5_routes.json")
ARCH = (52, 6656, 19968, 202048)
MLP = re.compile(r"layers\.(\d+)\.mlp\.(gate_up_proj|gate_proj|up_proj|down_proj)\.weight")


def model_config(source):
    config = json.loads((source / "config.json").read_text())
    if any(key in config for key in ("blood_quantization", "quantization_config", "quantization")):
        raise ValueError("Use original BF16 weights. For MLX Q4 weights use mac_pack.py.")
    cfg = config.get("text_config", {})
    shape = tuple(cfg.get(k) for k in ("num_hidden_layers", "hidden_size", "intermediate_size", "vocab_size"))
    if shape != ARCH or "dflash_config" in config:
        raise ValueError(f"Expected the Glimmer 1.5 target {ARCH}, found {shape}")
    for f in ("tokenizer.json", "tokenizer_config.json"):
        if not (source / f).is_file():
            raise FileNotFoundError(source / f)
    if not any(source.glob("*.safetensors")):
        raise FileNotFoundError(f"No BF16 shards in {source}")
    snap = source / "snapshot.json"
    return json.loads(snap.read_text()) if snap.is_file() else {}


def text_tensors(draft=False, repack=False):
    """HF source shapes consumed by the fixed Glimmer/DFlash graph.

    Validate individual members before fusing. A swap of K and Q widths could
    leave their fused size unchanged while silently corrupting every layer.
    """
    layers, h, ff, vocab = ARCH
    if repack and not draft:
        raise ValueError("The calibrated target path expects BF16 originals")
    graph = {}

    def matrix(stem, rows, columns):
        if repack:
            graph[stem+".weight"] = ("U32", (rows, columns//8))
            for suffix in (".scales", ".biases"):
                graph[stem+suffix] = ("BF16", (rows, columns//64))
        else:
            graph[stem+".weight"] = ("BF16", (rows,columns))

    def raw(name, *shape):
        graph[name] = ("BF16", shape)

    raw("norm.weight", h)
    if draft:
        matrix("fc", h, h*5)
        raw("hidden_norm.weight", h)
        raw("candidate_selector.hidden_projection.weight", 256, h)
        for side in ("predecessor", "successor"):
            raw(f"candidate_selector.{side}_codebook.weight", vocab, 256)
    else:
        matrix("embed_tokens", vocab, h)
        matrix("lm_head", vocab, h)
    for i in range(5 if draft else layers):
        root = f"layers.{i}."
        for which in ("input", "post_attention"):
            raw(root+which+"_layernorm.weight", h)
        if draft:
            for conv in ("attention_conv.", "mlp_conv."):
                raw(root+conv+"base_kernel", 2, 2, h)
                raw(root+conv+"kernel_projection.weight", h//4, h)
            for dim in ("q", "k"):
                raw(root+"self_attn."+dim+"_norm.weight", 128)
        else:
            raw(root+"pre_feedforward_layernorm.weight", h)
            raw(root+"post_feedforward_layernorm.weight", h)
            matrix(root+"self_attn.gate_proj", 4096, h)
        matrix(root+"self_attn.o_proj", h, 4096)
        matrix(root+"self_attn.q_proj", 4096, h)
        for dim in ("k", "v"):
            matrix(root+"self_attn."+dim+"_proj", 1024 if draft else 256, h)
        matrix(root+"mlp.down_proj", h, ff)
        for dim in ("gate", "up"):
            matrix(root+"mlp."+dim+"_proj", ff, h)
    return graph


def validate_text_tensors(tensors, *, draft=False, repack=False):
    expected = text_tensors(draft, repack)
    missing = sorted(expected.keys() - tensors.keys())
    unexpected = sorted(tensors.keys() - expected.keys())
    if missing or unexpected:
        raise ValueError(f"Checkpoint does not match the text graph. "
                         f"Missing {missing[:4]}, unexpected {unexpected[:4]}")
    for name, (dtype, shape) in expected.items():
        t = tensors[name]
        if t.dtype != dtype or t.shape != shape:
            raise ValueError(f"Expected {name} {dtype} {shape}, found {t.dtype} {t.shape}")

@lru_cache(maxsize=None)
def fixed_payload(code):
    """Size the embedding, attention blocks, and BF16 normalization tensors."""
    from mac_pack import Tensor, plan
    original = {key: Tensor(Path("unused"), 0, dims, dtype)
                for key, (dtype, dims) in text_tensors().items()}
    writer, _ = plan(original, False, "m5-plan", FIT[code].group, True,
                        lambda key: (FIT[code].bits, FIT[code].group))
    return writer.bytes - sum(h["data_offsets"][1] - h["data_offsets"][0]
                              for name, h in writer.header.items() if ".mlp." in name)


class Schedule:
    def __init__(self, name, snapshot=None, path=ROUTES):
        if name not in BASE:
            raise ValueError(f"Unknown target precision profile: {name}")
        self.name = name
        self.base = BASE[name]
        self.route = [self.base * ARCH[0]] * 2
        self.study = None
        self.commit = None
        if name in ("balanced", "compact", "small"):
            doc = json.loads(path.read_text())
            if doc["schema"] != "blood.m5.routes.v1" or doc["shape"] != list(ARCH):
                raise ValueError("Unsupported precision map")
            cfg = doc["profiles"][name]
            self.study = {k: v for k, v in cfg.items() if k not in ("gate", "down")}
            self.route = [cfg["gate"], cfg["down"]]
            self.commit = doc["revision"]
            if snapshot and snapshot.get("sha") and self.commit != snapshot["sha"]:
                raise ValueError("This layer map was fitted on a different source revision. "
                                 "Use a uniform profile or recalibrate the map.")
        self._resolve()

    def _resolve(self):
        if any(len(row) != ARCH[0] or not set(row) <= FIT.keys() for row in self.route):
            raise ValueError("Expected a valid gate/down precision for all 52 layers")
        self.used = sorted(set(self.base + "".join(self.route)))
        self.blocks = sorted({FIT[x].covariance for x in self.used})
        self.mixed = any(FIT[x].bits == 3 for x in self.used)

    @classmethod
    def from_plan(cls, filename, snapshot=None):
        """Apply a byte-budgeted allocation directly to the original tensors.

        Only accept projection formats with a calibrated M5 fit. No matrix or
        path named in the plan is opened. The materialized weights depend on
        the original source and the local fit implementation.
        """
        raw = Path(filename).read_bytes()
        return cls._from_record(json.loads(raw), snapshot, hashlib.sha256(raw).hexdigest())

    @classmethod
    def from_budget(cls, gb, snapshot=None, table=None):
        from score_mlp import plan_budget
        plan = plan_budget(gb, table)
        digest = hashlib.sha256(json.dumps(plan, sort_keys=True, allow_nan=False).encode()).hexdigest()
        return cls._from_record(plan, snapshot, digest)

    @classmethod
    def _from_record(cls, doc, snapshot, digest):
        if (not isinstance(doc, dict) or doc.get("schema") != "blood.mlp-plan.v1"
                or not isinstance(doc.get("choices"), list) or len(doc["choices"]) != ARCH[0]):
            raise ValueError("Provide a complete score_mlp.py allocation")
        if snapshot:
            for field, key in (("id", "source"), ("sha", "revision")):
                if snapshot.get(field) and snapshot[field] != doc.get(key):
                    raise ValueError("The allocation belongs to a different BF16 checkpoint")
        sha = doc.get("calibration_sha256")
        samples = doc.get("samples")
        if (not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha)
                or type(samples) is not int or samples <= 0):
            raise ValueError("Missing teacher activation provenance")
        # The attention and embeddings do not appear in the MLP optimization.
        # Infer their one global format from the exact fixed byte allowance.
        fixed = doc.get("fixed_bytes")
        heads = [letter for letter in sorted(set(BASE.values())) if fixed == fixed_payload(letter)]
        if len(heads) != 1 or type(fixed) is not int:
            raise ValueError("No M5 attention and embedding layout matches the allocation")
        basis = heads[0]
        lut = {(v.bits, v.group): key for key, v in FIT.items()}
        rows = [[], []]
        losses = []
        payload = 0
        _, h, f, _ = ARCH
        for ix, step in enumerate(doc["choices"]):
            if not isinstance(step, dict):
                raise ValueError(f"Bad route at layer {ix}")
            cost = 0
            for which, (name, count) in enumerate((("gate", 2*h*f), ("down", h*f))):
                part = step.get(name)
                if not isinstance(part, dict) or any(type(part.get(k)) is not int for k in ("bits", "group", "bytes")):
                    raise ValueError(f"Bad precision descriptor at layer {ix}")
                code = lut.get((part["bits"], part["group"]))
                if code is None:
                    raise ValueError(f"No M5 recipe for this format at layer {ix}")
                expected = count * part["bits"] // 8 + count // part["group"] * 4
                if part["bytes"] != expected:
                    raise ValueError(f"Projection byte mismatch at layer {ix}")
                cost += expected
                rows[which].append(code)
            err = step.get("error")
            if (step.get("bytes") != cost or type(err) not in (int, float)
                    or not 0 <= err < math.inf):
                raise ValueError(f"Invalid loss or payload at layer {ix}")
            payload += cost
            losses.append(err)
        budget = doc.get("budget_gb")
        if (type(budget) not in (int, float) or not 0 < budget < math.inf or
                payload != doc.get("mlp_bytes") or payload + fixed != doc.get("tensor_bytes") or
                payload + fixed > int(budget*1e9)):
            raise ValueError("Invalid M5 allocation budget")
        average = sum(losses)/len(losses)
        reported = doc.get("mean_relative_error")
        if type(reported) not in (int, float) or not math.isclose(reported, average, rel_tol=1e-12):
            raise ValueError("Inconsistent calibration score")
        out = cls("fast")
        out.name = "budget"
        out.base = basis
        out.route = list(map("".join, rows))
        out.study = dict(samples=samples, activation_sha256=sha,
                         payload_bytes=fixed+payload, calibration_mse=average,
                         budget_gb=budget, plan_sha256=digest)
        estimate = doc.get("estimate")
        if estimate is not None:
            ident = estimate.get("profile_sha256") if isinstance(estimate,dict) else None
            if not isinstance(ident,str) or not re.fullmatch(r"[a-f0-9]{64}",ident):
                raise ValueError("Missing latency profile hash")
            out.study["metal_profile_sha256"] = ident
        out.commit = doc.get("revision")
        out._resolve()
        return out


    def choose(self, key):
        if ".mlp." not in key:
            return self.base
        m = MLP.fullmatch(key)
        if not m or int(m[1]) >= ARCH[0]:
            raise ValueError(f"Unrecognized MLP projection {key}")
        return self.route[int(m[2] == "down_proj")][int(m[1])]

    def policy(self, key):
        fmt = FIT[self.choose(key)]
        return fmt.bits, fmt.group

    def report(self):
        p = dict(profile=self.name, base=self.base, gate=self.route[0], down=self.route[1],
                 group_settings={a: asdict(FIT[a]) for a in self.used},
                 calibration=self.study, fit_revision=self.commit)
        p["sha256"] = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()
        return p
