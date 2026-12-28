"""Local DFlash-2 BF16 fitting or exact repacking of the published QAT draft."""
import contextlib
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

from mac_pack import index, plan, run, PAGE
from m5_profiles import model_config
from tile_mac import LAYOUT


def describe_assistant(args, signature):
    root = args.source.resolve(strict=True)
    cfg = json.loads((root/"config.json").read_text())
    if (not cfg.get("dflash_config") or "blood_quantization" in cfg or
            cfg.get("hidden_size") != 6656 or cfg.get("num_hidden_layers") != 5 or
            cfg["dflash_config"]["block_size"] != 16 or cfg.get("vocab_size") != 202048):
        raise ValueError("Expected the original Glimmer 1.5 DFlash-2 assistant")
    if args.destination.is_symlink() or args.destination.exists():
        raise FileExistsError(args.destination)
    if root == args.destination.resolve() or root in args.destination.resolve().parents:
        raise ValueError("The assistant pack must be outside the original checkpoint")
    cached = args.profile == "dflash-qat"
    mode = "repack" if cached else "bf16-m5-dflash"
    if cached != bool(cfg.get("quantization")):
        raise ValueError("Select dflash for BF16 or dflash-qat for the published, group-64 MLX assistant")
    if cached and args.stats_only:
        raise ValueError("QAT repacking requires no activation measurements")
    base = args.target or root.parent/"source"
    target_stamp = None
    if not cached:
        snap = model_config(base)
        target_stamp = signature(base, snap)
        if base.resolve() == args.destination.resolve() or base.resolve() in args.destination.resolve().parents:
            raise ValueError("Do not write inside the target checkpoint")
    from m5_profiles import validate_text_tensors
    weights = index(root)
    validate_text_tensors(weights, draft=True, repack=cached)
    if not cached:
        validate_text_tensors(index(base))
    writer, work = plan(weights, True, mode, 256, True)
    original = sum(v.size for v in weights.values())
    shards = sorted(root.glob("*.safetensors"))
    version = [(v.name, v.stat().st_size, v.stat().st_mtime_ns) for v in [root/"config.json", *shards]]
    ref = hashlib.sha256(json.dumps([target_stamp, version]).encode()).hexdigest()
    return base, mode, ref, dict(profile=args.profile, original=original, packed=writer.bytes,
                                 estimated_cache=0 if cached else 350_000_000,
                                 network="dflash2", page_size=PAGE, fits={"q4_g256":sum(bool(w[2]) for w in work)})


def collect(target, source, stats, signature, emit):
    from calibrate_draft import Tokenizer, CALIBRATION, observe, read_model
    import mlx.core as mx
    import numpy as np
    key = dict(block=256, interval=5, width=16,
               corpus=hashlib.sha256(json.dumps(CALIBRATION).encode()).hexdigest(), checkpoint=signature)
    tag = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    directory = stats / ("dflash-"+tag[:26])
    index_file = directory/"index.json"
    if directory.exists():
        info = json.loads(index_file.read_text())
        if any(info.get(k) != v for k,v in key.items()):
            raise ValueError(f"Incompatible saved draft measurements in {directory}")
        return directory
    emit("calibration", "Measuring DFlash-2 inputs and committed target features", 7)
    model = read_model(target)
    tokenizer = Tokenizer.from_file(str(target/"tokenizer.json"))
    stats.mkdir(parents=True, exist_ok=True)
    energy = observe(model, source, tokenizer, interval=key["interval"], width=key["width"], covariance=key["block"])
    del model, tokenizer
    gc.collect()
    mx.clear_cache()
    with tempfile.TemporaryDirectory(dir=stats, prefix=".dflash-cal-") as temp:
        path = Path(temp)
        measured = int(energy["tokens"])
        keys=[]
        for name in list(energy):
            if not name.endswith("#moment"):
                continue
            x = energy.pop(name)
            name = name.removesuffix("#moment")
            diag = np.diagonal(x,axis1=-2,axis2=-1)
            if x.ndim != 3 or x.shape[1:] != (256,256) or (diag < 0).any() or diag.mean()<=0:
                raise ValueError(f"Unexpected DFlash-2 calibration at {name}")
            np.save(path/(name+".npy"), x / measured)
            keys.append(name)
        if len(keys)!=26:
            raise ValueError("Assistant activation probes incomplete")
        np.savez(path/"energy.npz", **energy)
        (path/"index.json").write_text(json.dumps(dict(kind="input_second_moment",tokens=measured,matrices=sorted(keys),**key),
                                                       indent=2)+"\n")
        if directory.exists():
            raise FileExistsError(directory)
        path.rename(directory)
    return directory


def convert_assistant(args, signature, emit):
    target, mode, stamp, info = describe_assistant(args, signature)
    emit("plan", f"DFlash-2 · {info['packed']/1e9:.2f} GB", 1, **info)
    if args.plan:
        return
    root=args.destination.parent
    root.mkdir(exist_ok=True,parents=True)
    stats=args.stats or root.parent/"calibration"
    if shutil.disk_usage(root).free < info["packed"] + info["estimated_cache"] + (512<<20):
        raise OSError("Insufficient space to save the assistant")
    for source in ([args.source] if mode=="repack" else [args.source,target]):
        if stats.resolve()==source.resolve() or source.resolve() in stats.resolve().parents:
            raise ValueError("Store calibration statistics outside the source checkpoint")
    fitter=None
    if mode!="repack":
        from group_cov import BlockRefinement
        from quantize_mac import MacQuantizer
        with contextlib.redirect_stdout(sys.stderr):
            stats_dir=collect(target,args.source,stats,stamp,emit)
        if args.stats_only:
            emit("ready", "Draft calibration complete", 100, file=str(stats_dir))
            return
        fitter=MacQuantizer(stats_dir/"energy.npz",8,5,.02,round_weights=True,
                            refinement=BlockRefinement(stats_dir,.45,34,3))
        emit("fit","Packing the calibrated five-layer assistant",36)
    else:
        emit("fit","Repacking trained draft codes and BF16 affine pairs",18)
    with tempfile.TemporaryDirectory(dir=root,prefix=".dflash-pack-") as tmp:
        stage=Path(tmp)/"model"
        with contextlib.redirect_stdout(sys.stderr):
            run(args.source, stage, mode, 256, quantizer=fitter, layout=LAYOUT)
        doc=json.loads((stage/"blood.json").read_text())
        if doc["packed_bytes"]!=info["packed"] or describe_assistant(args,signature)[2]!=stamp:
            raise ValueError("The assistant source or byte plan changed while converting")
        emit("check","Checking all DFlash-2 matrices",92)
        if mode=="repack":
            from verify_pack import verify
            with contextlib.redirect_stdout(sys.stderr):
                verify(args.source,stage)
        if args.destination.exists() or args.destination.is_symlink():
            raise FileExistsError(args.destination)
        stage.rename(args.destination)
    emit("ready","DFlash-2 pack ready for Blood",100,path=str(args.destination),file_bytes=doc["file_bytes"],**info)
