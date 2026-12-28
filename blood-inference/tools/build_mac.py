#!/usr/bin/env python3
"""Make a ready-to-load, calibrated Metal checkpoint from local BF16 weights.

The command is offline. It never modifies the original checkpoint or replaces
a model. MLX collects moments and runs the fitting kernels during conversion.
The resulting model, including tokenizer.btk, only needs Blood and Metal.
"""
import argparse
import contextlib
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from m5_profiles import BASE, FIT, Schedule, model_config

ROOT = Path(__file__).resolve().parents[2]
START = time.monotonic()
EVENTS = sys.stdout


def emit(stage, detail, percent=0, **fields):
    print(json.dumps(dict(stage=stage, detail=detail, percent=round(percent, 2),
                          seconds=round(time.monotonic() - START, 2), **fields),
                     allow_nan=False), file=EVENTS, flush=True)


def source_signature(source, snapshot):
    # Invalidate cached activations if a shard, the tokenizer or the model
    # config changes. A snapshot ID alone cannot detect locally edited shards.
    def signature(p):
        st = p.stat()
        return (p.name, st.st_size, st.st_mtime_ns)
    files = [source / "config.json", source / "tokenizer.json", *sorted(source.glob("*.safetensors"))]
    stamp = dict(source=snapshot.get("id"), revision=snapshot.get("sha"), files=list(map(signature,files)))
    return hashlib.sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest()


def tune_budget(args,snapshot):
    """Choose the target fit for this device without requiring converted packs."""
    import math
    from profile_mlp import observe, metal_budget, workload
    pct=args.metal_error_pct
    objective=getattr(args,"metal_workload",None) or "verify"
    if (args.budget_gb is None or args.legacy_q3 or args.stats_only or type(pct)not in(int,float)
            or not 0<=pct<=100 or not math.isfinite(args.budget_gb)):
        raise ValueError("Metal timing needs --budget-gb and v2 lanes with 0–100 percent extra calibration loss")
    # Validate available precision and the byte bound before probing a device.
    from score_mlp import precision_grid
    precision_grid(args.budget_gb)
    if args.metal_table:
        table=json.loads(args.metal_table.read_bytes())
    else:
        if args.plan:
            raise ValueError("--plan is CPU-only. Supply an existing --metal-table to estimate a tuned route")
        emit("metal", "Timing 3-bit and 4-bit projections on this Mac", .2)
        work=ROOT/".work"
        work.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work,prefix="blood-cost-") as folder:
            lib=args.metal_library or Path(folder)/"glimmer.metallib"
            if not args.metal_library:
                subprocess.run([str(ROOT/"script/compile_metal.sh"),str(lib)],check=True,
                               capture_output=True,text=True)
            if objective!="prefill":
                emit("metal", "Timing 16-row DFlash verification", .28)
                verify=observe([],lib,rows=16,passes=5,layers=12,reps=13)
            if objective!="verify":
                emit("metal", "Timing 256-row prompt tiles", .53)
                prompt=observe([],lib,rows=256,passes=5,layers=8,reps=7)
            if objective=="mixed":
                table=workload([(2,prompt),(16,verify)])
            else:
                table=prompt if objective=="prefill" else verify
    emit("metal","Fitting the layer map to the weight budget and measured GPU times",.8)
    doc=metal_budget(args.budget_gb,table,pct)
    digest=hashlib.sha256(json.dumps(doc,sort_keys=True,allow_nan=False).encode()).hexdigest()
    result=Schedule._from_record(doc,snapshot,digest)
    args.measured_profile=table
    args.measured_route=doc
    return result

def describe(args):
    from mac_pack import index, plan, PAGE
    src, dest = args.source.resolve(strict=True), args.destination
    if dest.is_symlink() or dest.exists():
        raise FileExistsError(f"Choose an unused pack name. Already exists: {dest}")
    if src == dest.resolve() or src in dest.resolve().parents:
        raise ValueError("The new pack must be outside the original checkpoint folder")
    snap = model_config(src)
    if getattr(args,"metal_error_pct",None) is not None:
        policy = tune_budget(args,snap)
    elif getattr(args, "mlp_plan", None):
        policy = Schedule.from_plan(args.mlp_plan, snap)
    elif getattr(args, "budget_gb", None) is not None:
        policy = Schedule.from_budget(args.budget_gb, snap)
    else:
        policy = Schedule(args.profile, snap)
    from m5_profiles import validate_text_tensors
    weights = index(src)
    validate_text_tensors(weights)
    writer, work = plan(weights, False, "bf16-" + policy.name, FIT[policy.base].group, True, policy.policy)
    if policy.study and policy.study["payload_bytes"] != writer.bytes:
        raise ValueError("The fitted byte budget does not match the planned model layout")
    policy.projections = sum(len(parts) for _, parts, bits, _ in work if bits)
    counts = {}
    for name, _, bits, group in work:
        if bits:
            key = policy.choose(name)
            counts[key] = counts.get(key, 0)+1
    raw = sum(v.size for v in weights.values())
    cache_bytes = int(1.95e9 * sum(policy.blocks) / 256) + (20 << 20)
    info = dict(profile=policy.name, original=raw, packed=writer.bytes, estimated_cache=cache_bytes,
                network="glimmer1.5", source_revision=snap.get("sha"), page_size=PAGE,
                fits={FIT[key].key: n for key, n in sorted(counts.items())}, blocks=policy.blocks)
    if getattr(args,"measured_route",None):
        info["mlp_estimate"]=args.measured_route["estimate"]
    if raw == 0 or info["packed"] >= raw:
        raise ValueError("No eligible original matrices")
    return policy, source_signature(src, snap), info


def prepare_stats(source, folder, blocks, signature):
    from quality import CALIBRATION, Tokenizer, calibrate, read_model
    corpus = hashlib.sha256(json.dumps(CALIBRATION).encode()).hexdigest()
    # The marker and identity are written in staging only after the last
    # calibration. Partial directories can never be mistaken for a cache hit.
    identity = dict(version=1, source=signature, corpus=corpus)
    root = folder / (signature[:16]+"-"+corpus[:12])
    files = {0: "energy.npz", **{n: f"moments-{n}" for n in blocks}}
    folder.mkdir(exist_ok=True, parents=True)
    if root.exists():
        if json.loads((root/"identity.json").read_text()) != identity:
            raise ValueError(f"Unrecognized calibration cache {root}")
        for n in blocks:
            filename = root/files[n]/"index.json"
            if filename.is_file():
                idx = json.loads(filename.read_text())
                if idx["block"] != n or idx["corpus"] != corpus:
                    raise ValueError(f"Invalid moment provenance: {filename}")
    missing = [n for n, file in files.items() if not (root/file).exists()]
    if missing:
        emit("calibration", "Loading the original BF16 text layers", 3)
        model = read_model(source)
        tok = Tokenizer.from_file(str(source/"tokenizer.json"))
        with tempfile.TemporaryDirectory(dir=folder, prefix=".collect-") as tmp:
            work = Path(tmp)
            for i, n in enumerate(missing):
                label = f"Collecting {n}-channel correlations" if n else "Collecting input energy"
                emit("calibration", label, 5+16*i/len(missing))
                calibrate(model, tok, work/files[n], n)
            if not root.exists():
                (work/"identity.json").write_text(json.dumps(identity, indent=2)+"\n")
                work.rename(root)
            else:
                for n in missing:
                    if (root/files[n]).exists():
                        raise ValueError(f"Another converter is writing {root}")
                    (work/files[n]).rename(root/files[n])
        del model, tok
        gc.collect()
        import mlx.core as mx
        mx.clear_cache()
    else:
        emit("calibration", "Reusing matching BF16 activation measurements", 20)
    return {n: root/key for n, key in files.items()}


class ProfileQuantizer:
    def __init__(self, policy, stats):
        from quantize_mac import MacQuantizer
        from group_cov import BlockRefinement
        self.policy = policy
        self.fitters = {}
        self.done = 0
        for name in policy.used:
            fit = FIT[name]
            refine = BlockRefinement(stats[fit.covariance], fit.mix, fit.moves, fit.pair_steps)
            self.fitters[name] = MacQuantizer(stats[0], 8, 5, 0.02, round_weights=True, refinement=refine)

    def __call__(self, name, arr, bits, group):
        recipe = self.policy.choose(name)
        if (bits, group) != self.policy.policy(name):
            raise ValueError(f"Writer and fitter disagree about {name}")
        if self.done % 8 == 0:
            emit("fit", f"Fitting {name} · {FIT[recipe].key}", 24+70*self.done/self.policy.projections, completed=self.done)
        yield from self.fitters[recipe](name, arr, bits, group)
        self.done += 1

    def report(self):
        reports = {k: f.report() for k, f in self.fitters.items() if f.size}
        if not reports:
            raise ValueError("No weight matrices were fitted")
        return dict(method="blood.m5.calibrated.v1", schedule=self.policy.report(), fits=reports)


def convert(args):
    if args.profile in ("dflash", "dflash-qat"):
        from draft_mac import convert_assistant
        return convert_assistant(args, source_signature, emit)
    from mac_pack import run
    from tile_mac import LAYOUT, MIXED, LANES
    profile, signature, info = describe(args)
    layout = LAYOUT if not profile.mixed else MIXED if getattr(args, 'legacy_q3', False) else LANES
    info['layout'] = layout
    emit("plan", f"{profile.name.capitalize()} · {info['packed']/1e9:.2f} GB", 1, **info)
    if args.plan:
        return
    if not args.engine.is_file() or not os.access(args.engine, os.X_OK):
        raise FileNotFoundError(f"Build the Blood worker or specify --engine. Missing {args.engine}")
    root = args.destination.parent
    root.mkdir(parents=True, exist_ok=True)
    stats = args.stats or root.parent/"calibration"
    if stats.resolve() == args.source.resolve() or args.source.resolve() in stats.resolve().parents:
        raise ValueError("Use a calibration folder outside the original checkpoint")
    if shutil.disk_usage(root).free < info["packed"] + info["estimated_cache"] + (1<<30):
        raise OSError("Insufficient capacity for the new pack and calibration statistics")
    # Keep child tool progress on stderr. Stdout is a JSON event stream for
    # the Lab conversion sheet or automation-free command line use.
    with contextlib.redirect_stdout(sys.stderr):
        paths = prepare_stats(args.source, stats, profile.blocks, signature)
    if args.stats_only:
        emit("ready", "Calibration complete", 100, files={str(k): str(p) for k,p in paths.items()})
        return
    fit = ProfileQuantizer(profile, paths)
    with tempfile.TemporaryDirectory(dir=root, prefix=".m5-convert-") as tmp:
        stage = Path(tmp)/"model"
        mode = "bf16-m5-" + profile.name
        with contextlib.redirect_stdout(sys.stderr):
            run(args.source, stage, mode, FIT[profile.base].group, quantizer=fit, profile=profile.policy,
                layout=layout)
        if getattr(args,"measured_route",None):
            for name,record in [("metal-timings",args.measured_profile),("mlp-plan",args.measured_route)]:
                (stage/(name+".json")).write_text(json.dumps(record,allow_nan=False,indent=2)+"\n")
        manifest = json.loads((stage/"blood.json").read_text())
        if manifest["packed_bytes"] != info["packed"] or source_signature(args.source, model_config(args.source)) != signature:
            raise ValueError("The source or the byte plan changed while packing")
        emit("tokenizer", "Compiling and verifying the Blood tokenizer", 96)
        ret = subprocess.run([str(args.engine.resolve()), "compile-tokenizer", str(stage)],
                             check=True, capture_output=True, text=True)
        manifest["tokenizer"] = {"bytes": (stage/"tokenizer.btk").stat().st_size,
                                 "source_sha256": hashlib.sha256((stage/"tokenizer.json").read_bytes()).hexdigest()}
        (stage/"blood.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
        if args.destination.exists() or args.destination.is_symlink():
            raise FileExistsError(args.destination)
        stage.rename(args.destination)
    emit("ready", "Pack ready for Blood", 100, path=str(args.destination),
         file_bytes=manifest["file_bytes"], tokenizer=ret.stdout.strip(), **info)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Folder of original BF16 Glimmer 1.5 safetensor shards")
    p.add_argument("destination", type=Path, help="New local model folder. Existing packs are preserved")
    route = p.add_mutually_exclusive_group()
    route.add_argument("--budget-gb", type=float, help="Optimize gate/up and down precision for a maximum tensor payload in decimal GB")
    route.add_argument("--mlp-plan", type=Path, help="Refit this score_mlp.py byte allocation directly from BF16")
    route.add_argument("--profile", choices=(*BASE,"dflash","dflash-qat"), default="balanced")
    p.add_argument("--metal-error-pct",type=float,help="Use measured MLP timings with --budget-gb, allowing this percentage increase in calibration error")
    p.add_argument("--metal-workload",choices=("verify","prefill","mixed"),
                   help="Measure 16-row verification, 256-row prefill, or two prompt tiles plus 16 verification rounds")
    timing=p.add_mutually_exclusive_group()
    timing.add_argument("--metal-table",type=Path,help="Reuse a measured profile_mlp.py table (also permits CPU planning)")
    timing.add_argument("--metal-library",type=Path,help="Benchmark this compiled .metallib instead of compiling from the current source")
    p.add_argument("--legacy-q3", action="store_true", help="Write v1 Q3 strips for older mixed readers. The M5 default is v2 lane triples.")
    p.add_argument("--target", type=Path, help="Original BF16 Glimmer for --profile dflash activation probes. Defaults to source beside the assistant")
    p.add_argument("--stats", type=Path, help="Directory for reusable, source-specific activation statistics")
    p.add_argument("--engine", type=Path, default=ROOT/"blood-inference/blood-inference")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Check all source tensors and estimate bytes. CPU only")
    mode.add_argument("--stats-only", action="store_true", help="Prepare statistics without writing a model")
    a = p.parse_args()
    if a.metal_error_pct is not None and a.budget_gb is None:
        p.error("--metal-error-pct must accompany a custom --budget-gb")
    if a.metal_workload and (a.metal_table or a.metal_error_pct is None):
        p.error("Set --metal-error-pct and omit --metal-table for live workload selection")
    if (a.metal_table or a.metal_library) and a.metal_error_pct is None:
        p.error("Set --metal-error-pct to use a timing table or library")
    try:
        convert(a)
    except (OSError, ValueError, IndexError, KeyError, ImportError, RuntimeError, subprocess.SubprocessError) as e:
        msg = str(e)
        if isinstance(e, subprocess.CalledProcessError):
            msg = (e.stderr or e.stdout or msg)[:400]
        emit("error", msg)
        raise SystemExit(1) from e


if __name__ == "__main__":
    main()
