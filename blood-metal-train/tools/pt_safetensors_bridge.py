#!/usr/bin/env python3
"""Generic PyTorch <-> safetensors / NumPy (.npy/.npz) bridge CLI.

Requires no external `safetensors` package; writes and reads the standard
8-byte-aligned little-endian safetensors wire format using the Python stdlib.
PyTorch (`torch`) is imported lazily only for `.pt` subcommands (`pt2st`,
`st2pt`, and `inspect` on `.pt`/`.pth`/`.bin`/`.ckpt` files).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import struct
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

MAX_HEADER_BYTES = 100_000_000

ST_DTYPE_SIZE: Dict[str, int] = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "U64": 8,
    "I32": 4,
    "U32": 4,
    "I16": 2,
    "U16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}

NPY_BASE_TO_ST: Dict[str, Tuple[str, int]] = {
    "f8": ("F64", 8),
    "f4": ("F32", 4),
    "f2": ("F16", 2),
    "i8": ("I64", 8),
    "u8": ("U64", 8),
    "i4": ("I32", 4),
    "u4": ("U32", 4),
    "i2": ("I16", 2),
    "u2": ("U16", 2),
    "i1": ("I8", 1),
    "u1": ("U8", 1),
    "b1": ("BOOL", 1),
    "b": ("I8", 1),
    "B": ("U8", 1),
}

COMMON_STATE_DICT_KEYS = (
    "state_dict",
    "model_state_dict",
    "model",
    "module",
    "weights",
    "params",
    "ema_state_dict",
)


def _numel(shape: Sequence[int]) -> int:
    n = 1
    for d in shape:
        if d < 0:
            raise ValueError(f"negative dimension {d} in shape {list(shape)}")
        n *= int(d)
    return n


def _byteswap(raw: bytes, itemsize: int) -> bytes:
    if itemsize <= 1:
        return raw
    if len(raw) % itemsize != 0:
        raise ValueError(f"buffer length {len(raw)} not divisible by itemsize {itemsize}")
    out = bytearray(len(raw))
    for i in range(0, len(raw), itemsize):
        out[i : i + itemsize] = raw[i : i + itemsize][::-1]
    return bytes(out)


def _write_safetensors(
    output_path: Path,
    tensors: Sequence[Tuple[str, str, Sequence[int], bytes]],
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    header: Dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    cursor = 0
    seen = set()
    for name, dtype, shape, raw in tensors:
        if name == "__metadata__":
            raise ValueError("tensor name '__metadata__' is reserved")
        if name in seen:
            raise ValueError(f"duplicate tensor name '{name}'")
        seen.add(name)
        if dtype not in ST_DTYPE_SIZE:
            raise ValueError(f"unsupported safetensors dtype '{dtype}' for '{name}'")
        expected = _numel(shape) * ST_DTYPE_SIZE[dtype]
        if len(raw) != expected:
            raise ValueError(
                f"tensor '{name}' byte length {len(raw)} != expected {expected} "
                f"for {dtype} {list(shape)}"
            )
        end = cursor + expected
        header[name] = {
            "dtype": dtype,
            "shape": [int(d) for d in shape],
            "data_offsets": [cursor, end],
        }
        cursor = end

    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for _, _, _, raw in tensors:
            fh.write(raw)


def _read_safetensors_header(path: Path) -> Tuple[Dict[str, Dict[str, object]], Dict[str, str], int]:
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"{path}: truncated safetensors header length")
    with path.open("rb") as fh:
        len_raw = fh.read(8)
        if len(len_raw) != 8:
            raise ValueError(f"{path}: truncated safetensors header length")
        (hdr_len,) = struct.unpack("<Q", len_raw)
        if hdr_len > MAX_HEADER_BYTES:
            raise ValueError(f"{path}: header length {hdr_len} exceeds {MAX_HEADER_BYTES}")
        if 8 + hdr_len > file_size:
            raise ValueError(f"{path}: truncated header ({8 + hdr_len} > {file_size})")
        hdr_raw = fh.read(hdr_len)
        if len(hdr_raw) != hdr_len:
            raise ValueError(f"{path}: truncated header ({len(hdr_raw)} < {hdr_len})")

    header = json.loads(hdr_raw.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"{path}: safetensors header root must be a JSON object")

    metadata: Dict[str, str] = {}
    entries: Dict[str, Dict[str, object]] = {}
    base = 8 + hdr_len
    for name, desc in header.items():
        if name == "__metadata__":
            if isinstance(desc, dict):
                metadata = {str(k): str(v) for k, v in desc.items()}
            continue
        if not isinstance(desc, dict):
            raise ValueError(f"{path}: invalid descriptor for '{name}'")
        dtype = desc.get("dtype")
        shape = desc.get("shape")
        offsets = desc.get("data_offsets")
        if (
            not isinstance(dtype, str)
            or not isinstance(shape, list)
            or not isinstance(offsets, list)
            or len(offsets) != 2
        ):
            raise ValueError(f"{path}: malformed descriptor for '{name}'")
        if dtype not in ST_DTYPE_SIZE:
            raise ValueError(f"{path}: unsupported safetensors dtype '{dtype}' for '{name}'")
        dims: List[int] = []
        for d in shape:
            if not isinstance(d, int) or isinstance(d, bool) or d < 0:
                raise ValueError(f"{path}: invalid shape dimension {d!r} for '{name}'")
            dims.append(d)
        raw_start, raw_end = offsets[0], offsets[1]
        if (
            not isinstance(raw_start, int)
            or isinstance(raw_start, bool)
            or not isinstance(raw_end, int)
            or isinstance(raw_end, bool)
        ):
            raise ValueError(f"{path}: invalid data_offsets {offsets!r} for '{name}'")
        start, end = raw_start, raw_end
        if start < 0 or start > end or base + end > file_size:
            raise ValueError(f"{path}: invalid data_offsets [{start}, {end}] for '{name}'")
        expected = _numel(dims) * ST_DTYPE_SIZE[dtype]
        if end - start != expected:
            raise ValueError(
                f"{path}: data_offsets span {end - start} != expected {expected} "
                f"for '{name}' ({dtype} {dims})"
            )
        entries[name] = {"dtype": dtype, "shape": dims, "start": start, "end": end}

    spans = sorted(
        (int(info["start"]), int(info["end"]), name)  # type: ignore[arg-type]
        for name, info in entries.items()
        if int(info["start"]) < int(info["end"])  # type: ignore[arg-type]
    )
    prev_end = 0
    prev_name = ""
    for start, end, name in spans:
        if start < prev_end:
            raise ValueError(
                f"{path}: overlapping data_offsets for '{prev_name}' (end {prev_end}) "
                f"and '{name}' ([{start}, {end}])"
            )
        prev_end = end
        prev_name = name
    return entries, metadata, base


def _read_safetensors_all(path: Path) -> Tuple[Dict[str, Tuple[str, List[int], bytes]], Dict[str, str]]:
    entries, metadata, base = _read_safetensors_header(path)
    out: Dict[str, Tuple[str, List[int], bytes]] = {}
    with path.open("rb") as fh:
        for name, info in entries.items():
            start = int(info["start"])  # type: ignore[arg-type]
            end = int(info["end"])  # type: ignore[arg-type]
            fh.seek(base + start)
            raw = fh.read(end - start)
            if len(raw) != end - start:
                raise ValueError(f"{path}: truncated tensor payload for '{name}'")
            out[name] = (str(info["dtype"]), list(info["shape"]), raw)  # type: ignore[arg-type]
    return out, metadata


def _parse_npy_bytes(buf: bytes, label: str, read_data: bool = True) -> Tuple[str, List[int], bytes]:
    if len(buf) < 10 or buf[:6] != b"\x93NUMPY":
        raise ValueError(f"{label}: invalid .npy magic")
    major, minor = buf[6], buf[7]
    if (major, minor) == (1, 0):
        (hdr_len,) = struct.unpack("<H", buf[8:10])
        hdr_start = 10
    elif (major, minor) in ((2, 0), (3, 0)):
        if len(buf) < 12:
            raise ValueError(f"{label}: truncated .npy v{major}.0 header")
        (hdr_len,) = struct.unpack("<I", buf[8:12])
        hdr_start = 12
    else:
        raise ValueError(f"{label}: unsupported .npy version {major}.{minor}")

    if hdr_len > MAX_HEADER_BYTES:
        raise ValueError(f"{label}: .npy header length {hdr_len} exceeds {MAX_HEADER_BYTES}")
    data_off = hdr_start + hdr_len
    if data_off > len(buf):
        raise ValueError(f"{label}: truncated .npy header")
    enc = "utf-8" if major >= 3 else "latin1"
    try:
        hdr = ast.literal_eval(buf[hdr_start:data_off].decode(enc).strip())
    except (SyntaxError, KeyError, TypeError, RecursionError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"{label}: malformed .npy header: {exc}") from exc
    if not isinstance(hdr, dict):
        raise ValueError(f"{label}: .npy header is not a dict")
    try:
        fortran = hdr["fortran_order"]
        descr = hdr["descr"]
        raw_shape = hdr["shape"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{label}: .npy header missing required key {exc}") from exc
    if not isinstance(fortran, bool):
        raise ValueError(f"{label}: .npy fortran_order must be a bool")
    if fortran:
        raise ValueError(f"{label}: fortran_order=True .npy arrays are not supported")
    if not isinstance(descr, str):
        raise ValueError(f"{label}: .npy descr must be a string")
    if not isinstance(raw_shape, (tuple, list)):
        raise ValueError(f"{label}: .npy shape must be a tuple or list")
    shape: List[int] = []
    for d in raw_shape:
        if not isinstance(d, int) or isinstance(d, bool) or d < 0:
            raise ValueError(f"{label}: invalid .npy shape dimension {d!r}")
        shape.append(d)

    endian = descr[0] if descr and descr[0] in "<>=|" else "="
    base = descr[1:] if descr and descr[0] in "<>=|" else descr
    if base not in NPY_BASE_TO_ST:
        raise ValueError(f"{label}: unsupported .npy dtype '{descr}'")
    st_dtype, itemsize = NPY_BASE_TO_ST[base]
    if endian == "|" and itemsize > 1:
        raise ValueError(f"{label}: invalid byte-order '|' for multi-byte dtype '{descr}'")
    expected = _numel(shape) * itemsize
    if not read_data:
        return st_dtype, shape, b""
    if data_off + expected > len(buf):
        raise ValueError(f"{label}: truncated .npy payload")
    raw = buf[data_off : data_off + expected]
    if (endian == ">" or (endian == "=" and sys.byteorder != "little")) and itemsize > 1:
        raw = _byteswap(raw, itemsize)
    return st_dtype, shape, raw


def _import_torch():
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise SystemExit("error: PyTorch (`torch`) is required for this command") from exc
    return torch


def _extract_state_dict(obj: object, torch, key: Optional[str]) -> Dict[str, object]:
    if key:
        cur = obj
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            for part in key.split("."):
                if not isinstance(cur, dict) or part not in cur:
                    raise ValueError(f"key '{key}' not found in checkpoint")
                cur = cur[part]
        if not isinstance(cur, dict):
            raise ValueError(f"checkpoint entry '{key}' is not a dict")
        return cur

    if hasattr(obj, "state_dict") and callable(getattr(obj, "state_dict")):
        sd = obj.state_dict()  # type: ignore[operator]
        if isinstance(sd, dict):
            return sd

    if not isinstance(obj, dict):
        raise ValueError(f"unsupported checkpoint root type: {type(obj).__name__}")

    if obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
        return obj

    for candidate in COMMON_STATE_DICT_KEYS:
        sub = obj.get(candidate)
        if isinstance(sub, dict) and any(isinstance(v, torch.Tensor) for v in sub.values()):
            return sub
        if hasattr(sub, "state_dict") and callable(getattr(sub, "state_dict")):
            return sub.state_dict()

    if any(isinstance(v, torch.Tensor) for v in obj.values()):
        return obj
    raise ValueError(
        "could not locate tensor state_dict in checkpoint; pass --key explicitly "
        f"(available top-level keys: {sorted(str(k) for k in obj.keys())})"
    )


def _tensor_to_st(t, torch, name: str, cast_f64: bool) -> Tuple[str, List[int], bytes]:
    dtype_map = {
        torch.float32: ("F32", 4, torch.float32),
        torch.float16: ("F16", 2, torch.float16),
        torch.bfloat16: ("BF16", 2, torch.uint16),
        torch.int64: ("I64", 8, torch.int64),
        torch.int32: ("I32", 4, torch.int32),
        torch.int16: ("I16", 2, torch.int16),
        torch.int8: ("I8", 1, torch.int8),
        torch.uint8: ("U8", 1, torch.uint8),
        torch.bool: ("BOOL", 1, torch.bool),
    }
    if t.dtype == torch.float64 and cast_f64:
        t = t.to(torch.float32)
    if t.dtype not in dtype_map:
        raise ValueError(
            f"tensor '{name}' has unsupported dtype {t.dtype} "
            "(supported: float32, float16, bfloat16, int64, int32, int16, int8, uint8, bool)"
        )
    st_dtype, itemsize, view_dtype = dtype_map[t.dtype]
    cpu_t = t.detach().cpu().contiguous()
    if cpu_t.dtype != view_dtype:
        cpu_t = cpu_t.view(view_dtype)
    if cpu_t.numel() == 0:
        raw = b""
    else:
        raw = bytes(cpu_t.untyped_storage()) if hasattr(cpu_t, "untyped_storage") else cpu_t.numpy().tobytes()
        expected = cpu_t.numel() * itemsize
        if len(raw) != expected:
            off = cpu_t.storage_offset() * itemsize
            raw = raw[off : off + expected]
        if sys.byteorder != "little" and itemsize > 1:
            raw = _byteswap(raw, itemsize)
    return st_dtype, [int(d) for d in cpu_t.shape], raw


def _cmd_pt2st(args: argparse.Namespace) -> int:
    torch = _import_torch()
    in_path = Path(args.input)
    out_path = Path(args.output)
    try:
        obj = torch.load(in_path, map_location="cpu", weights_only=not args.allow_pickle)
    except Exception as exc:
        if not args.allow_pickle:
            raise SystemExit(
                f"error: failed loading {in_path} with weights_only=True ({exc}); "
                "re-run with --allow-pickle only for trusted checkpoints"
            ) from exc
        raise

    sd = _extract_state_dict(obj, torch, args.key)
    prefixes: List[str] = args.strip_prefix or []
    tensors: List[Tuple[str, str, List[int], bytes]] = []
    skipped = 0
    for raw_name, val in sorted(sd.items(), key=lambda kv: str(kv[0])):
        if not isinstance(val, torch.Tensor):
            skipped += 1
            continue
        name = str(raw_name)
        for pref in prefixes:
            if name.startswith(pref):
                name = name[len(pref) :]
        st_dtype, shape, raw = _tensor_to_st(val, torch, name, args.cast_f64)
        tensors.append((name, st_dtype, shape, raw))

    if not tensors:
        raise SystemExit(f"error: no tensors found in {in_path}")

    meta: Dict[str, str] = {"format": "pt"}
    for item in args.metadata or []:
        if "=" not in item:
            raise SystemExit(f"error: --metadata entry '{item}' must be key=value")
        k, v = item.split("=", 1)
        meta[k] = v

    _write_safetensors(out_path, tensors, meta)
    total_params = sum(_numel(s) for _, _, s, _ in tensors)
    msg = f"wrote {len(tensors)} tensors ({total_params} params) to {out_path}"
    if skipped:
        msg += f" (skipped {skipped} non-tensor entries)"
    print(msg)
    return 0


def _cmd_st2pt(args: argparse.Namespace) -> int:
    torch = _import_torch()
    in_path = Path(args.input)
    out_path = Path(args.output)
    st_to_torch = {
        "F32": (torch.float32, 4, torch.float32),
        "F16": (torch.float16, 2, torch.float16),
        "BF16": (torch.bfloat16, 2, torch.uint16),
        "F64": (torch.float64, 8, torch.float64),
        "I64": (torch.int64, 8, torch.int64),
        "I32": (torch.int32, 4, torch.int32),
        "I16": (torch.int16, 2, torch.int16),
        "I8": (torch.int8, 1, torch.int8),
        "U8": (torch.uint8, 1, torch.uint8),
        "BOOL": (torch.bool, 1, torch.bool),
    }
    loaded, _ = _read_safetensors_all(in_path)
    state_dict: Dict[str, object] = {}
    for name, (dtype, shape, raw) in loaded.items():
        if dtype not in st_to_torch:
            raise SystemExit(f"error: tensor '{name}' has unsupported dtype '{dtype}' for st2pt")
        target_dt, itemsize, buf_dt = st_to_torch[dtype]
        if _numel(shape) == 0:
            t = torch.empty(shape, dtype=target_dt)
        else:
            payload = _byteswap(raw, itemsize) if (sys.byteorder != "little" and itemsize > 1) else raw
            t = torch.frombuffer(bytearray(payload), dtype=buf_dt).reshape(shape).clone()
            if buf_dt != target_dt:
                t = t.view(target_dt)
        state_dict[name] = t

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload_obj = {args.wrap_key: state_dict} if args.wrap_key else state_dict
    torch.save(payload_obj, out_path)
    total_params = sum(int(t.numel()) for t in state_dict.values())  # type: ignore[union-attr]
    print(f"wrote {len(state_dict)} tensors ({total_params} params) to {out_path}")
    return 0


def _print_rows(rows: Sequence[Tuple[str, str, Sequence[int], int]], metadata: Optional[Dict[str, str]] = None) -> None:
    if metadata:
        print(f"metadata: {json.dumps(metadata, sort_keys=True)}")
    total_params = 0
    total_bytes = 0
    for name, dtype, shape, nbytes in sorted(rows, key=lambda r: r[0]):
        n = _numel(shape)
        total_params += n
        total_bytes += nbytes
        print(f"  {name}: {dtype} {list(shape)} ({nbytes} bytes)")
    print(f"total: {len(rows)} tensors, {total_params} params, {total_bytes} bytes")


def _cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.input)
    suf = path.suffix.lower()
    if suf == ".safetensors":
        entries, meta, _ = _read_safetensors_header(path)
        rows = [
            (name, str(info["dtype"]), list(info["shape"]), int(info["end"]) - int(info["start"]))  # type: ignore[arg-type]
            for name, info in entries.items()
        ]
        _print_rows(rows, meta)
        return 0
    if suf == ".npy":
        with path.open("rb") as fh:
            prefix = fh.read(10)
            if len(prefix) == 10 and prefix[:6] == b"\x93NUMPY":
                major = prefix[6]
                need = 0
                if major == 1:
                    (need,) = struct.unpack("<H", prefix[8:10])
                elif major in (2, 3):
                    prefix += fh.read(2)
                    if len(prefix) == 12:
                        (need,) = struct.unpack("<I", prefix[8:12])
                        if need > MAX_HEADER_BYTES:
                            raise ValueError(f"{path}: .npy header length {need} exceeds {MAX_HEADER_BYTES}")
                if need > 0:
                    prefix += fh.read(need)
        dtype, shape, _ = _parse_npy_bytes(prefix, str(path), read_data=False)
        nbytes = _numel(shape) * ST_DTYPE_SIZE[dtype]
        _print_rows([(path.stem, dtype, shape, nbytes)])
        return 0
    if suf == ".npz":
        rows = []
        with zipfile.ZipFile(path, "r") as zf:
            for info in zf.infolist():
                if not info.filename.endswith(".npy"):
                    continue
                with zf.open(info, "r") as fh:
                    prefix = fh.read(min(info.file_size, 1_048_576))
                dtype, shape, _ = _parse_npy_bytes(prefix, f"{path}:{info.filename}", read_data=False)
                nbytes = _numel(shape) * ST_DTYPE_SIZE[dtype]
                rows.append((info.filename[:-4], dtype, shape, nbytes))
        _print_rows(rows)
        return 0

    torch = _import_torch()
    obj = torch.load(path, map_location="cpu", weights_only=not args.allow_pickle)
    sd = _extract_state_dict(obj, torch, args.key)
    rows = []
    for name, val in sd.items():
        if isinstance(val, torch.Tensor):
            rows.append((str(name), str(val.dtype).replace("torch.", ""), list(val.shape), int(val.numel()) * int(val.element_size())))
    _print_rows(rows)
    return 0


def _collect_pack_inputs(inputs: Sequence[str]) -> List[Path]:
    files: List[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() in (".npy", ".npz"):
                    files.append(child)
        elif p.is_file():
            files.append(p)
        else:
            raise SystemExit(f"error: input path not found: {p}")
    return files


def _cmd_pack_dir(args: argparse.Namespace) -> int:
    max_bytes = int(args.max_bytes)
    if max_bytes < 0:
        raise ValueError("--max-bytes must be >= 0")
    files = _collect_pack_inputs(args.inputs)
    if not files:
        raise SystemExit("error: no .npy or .npz files found to pack")
    use_prefix = (len(files) > 1 or args.prefix_key) and not args.no_prefix
    tensors: List[Tuple[str, str, List[int], bytes]] = []
    total_read = 0
    for f in files:
        suf = f.suffix.lower()
        if suf == ".npy":
            rem = max_bytes - total_read
            fsize = f.stat().st_size
            if fsize > rem:
                raise ValueError(f"{f}: file size {fsize} exceeds remaining --max-bytes {rem} (limit {max_bytes})")
            with f.open("rb") as fh:
                file_raw = fh.read(rem + 1)
            if len(file_raw) > rem:
                raise ValueError(f"{f}: file size exceeds remaining --max-bytes {rem} (limit {max_bytes})")
            total_read += len(file_raw)
            dtype, shape, raw = _parse_npy_bytes(file_raw, str(f))
            tensors.append((f.stem, dtype, shape, raw))
        elif suf == ".npz":
            with zipfile.ZipFile(f, "r") as zf:
                for info in sorted(zf.infolist(), key=lambda i: i.filename):
                    if not info.filename.endswith(".npy"):
                        continue
                    rem = max_bytes - total_read
                    if info.file_size > rem:
                        raise ValueError(
                            f"{f}:{info.filename}: uncompressed size {info.file_size} exceeds "
                            f"remaining --max-bytes {rem} (limit {max_bytes})"
                        )
                    with zf.open(info, "r") as fh:
                        entry_raw = fh.read(rem + 1)
                    if len(entry_raw) > rem:
                        raise ValueError(
                            f"{f}:{info.filename}: decompressed size exceeds "
                            f"remaining --max-bytes {rem} (limit {max_bytes})"
                        )
                    total_read += len(entry_raw)
                    dtype, shape, raw = _parse_npy_bytes(entry_raw, f"{f}:{info.filename}")
                    stem = info.filename[:-4]
                    key = f"{f.stem}.{stem}" if use_prefix else stem
                    tensors.append((key, dtype, shape, raw))
        else:
            raise SystemExit(f"error: unsupported pack-dir input '{f}' (expected .npy or .npz)")

    out_path = Path(args.output)
    _write_safetensors(out_path, tensors, {"format": "numpy"})
    total_params = sum(_numel(s) for _, _, s, _ in tensors)
    print(f"packed {len(tensors)} tensors ({total_params} params) into {out_path}")
    return 0


def _decode_to_floats(dtype: str, raw: bytes) -> List[float]:
    if not raw:
        return []
    if dtype == "F32":
        return list(struct.unpack(f"<{len(raw) // 4}f", raw))
    if dtype == "F64":
        return list(struct.unpack(f"<{len(raw) // 8}d", raw))
    if dtype == "F16":
        return list(struct.unpack(f"<{len(raw) // 2}e", raw))
    if dtype == "BF16":
        words = struct.unpack(f"<{len(raw) // 2}H", raw)
        return [struct.unpack("<f", struct.pack("<I", w << 16))[0] for w in words]
    fmt_map = {
        "I64": ("q", 8),
        "U64": ("Q", 8),
        "I32": ("i", 4),
        "U32": ("I", 4),
        "I16": ("h", 2),
        "U16": ("H", 2),
        "I8": ("b", 1),
        "U8": ("B", 1),
        "BOOL": ("?", 1),
    }
    if dtype in fmt_map:
        code, sz = fmt_map[dtype]
        return [float(v) for v in struct.unpack(f"<{len(raw) // sz}{code}", raw)]
    raise ValueError(f"unsupported dtype '{dtype}' for verify-pair")


def _cmd_verify_pair(args: argparse.Namespace) -> int:
    a, _ = _read_safetensors_all(Path(args.file_a))
    b, _ = _read_safetensors_all(Path(args.file_b))
    keys_a = set(a.keys())
    keys_b = set(b.keys())
    only_a = sorted(keys_a - keys_b)
    only_b = sorted(keys_b - keys_a)
    ok = True
    if only_a:
        print(f"MISSING in {args.file_b}: {only_a}")
        ok = False
    if only_b:
        print(f"EXTRA in {args.file_b}: {only_b}")
        ok = False

    global_max_abs = 0.0
    global_max_rel = 0.0
    for name in sorted(keys_a & keys_b):
        dt_a, sh_a, raw_a = a[name]
        dt_b, sh_b, raw_b = b[name]
        if sh_a != sh_b:
            print(f"SHAPE MISMATCH {name}: {sh_a} vs {sh_b}")
            ok = False
            continue
        if dt_a != dt_b and not args.allow_dtype_mismatch:
            print(f"DTYPE MISMATCH {name}: {dt_a} vs {dt_b}")
            ok = False
            continue
        vals_a = _decode_to_floats(dt_a, raw_a)
        vals_b = _decode_to_floats(dt_b, raw_b)
        max_abs = 0.0
        max_rel = 0.0
        nonfinite_mismatch = 0
        for x, y in zip(vals_a, vals_b):
            if math.isnan(x) or math.isnan(y):
                if not (math.isnan(x) and math.isnan(y)):
                    nonfinite_mismatch += 1
                continue
            if math.isinf(x) or math.isinf(y):
                if x != y:
                    nonfinite_mismatch += 1
                continue
            d = abs(x - y)
            if d > max_abs:
                max_abs = d
            denom = max(abs(x), abs(y))
            if denom > 0.0:
                rel = d / denom
                if rel > max_rel:
                    max_rel = rel
        if max_abs > global_max_abs:
            global_max_abs = max_abs
        if max_rel > global_max_rel:
            global_max_rel = max_rel
        status = "OK"
        if nonfinite_mismatch > 0 or (args.atol is not None and max_abs > args.atol):
            status = "FAIL"
            ok = False
        print(f"  [{status}] {name}: max_abs={max_abs:.6e} max_rel={max_rel:.6e} nonfinite_mismatch={nonfinite_mismatch}")

    print(f"summary: shared={len(keys_a & keys_b)} max_abs={global_max_abs:.6e} max_rel={global_max_rel:.6e}")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generic PyTorch <-> safetensors / NumPy bridge.")
    sub = p.add_subparsers(dest="command", required=True)

    p_pt2st = sub.add_parser("pt2st", help="Convert a PyTorch checkpoint to .safetensors.")
    p_pt2st.add_argument("input", help="Input .pt checkpoint path.")
    p_pt2st.add_argument("output", help="Output .safetensors path.")
    p_pt2st.add_argument("--key", default=None, help="Optional dict key (or dotted path) holding state_dict.")
    p_pt2st.add_argument("--strip-prefix", action="append", default=[], help="Prefix to strip from tensor names (repeatable).")
    p_pt2st.add_argument("--metadata", action="append", default=[], help="Optional __metadata__ entry as key=value (repeatable).")
    p_pt2st.add_argument("--cast-f64", action="store_true", help="Cast float64 tensors to float32 before writing.")
    p_pt2st.add_argument("--allow-pickle", action="store_true", help="Pass weights_only=False to torch.load (trusted files only).")
    p_pt2st.set_defaults(func=_cmd_pt2st)

    p_st2pt = sub.add_parser("st2pt", help="Convert a .safetensors file to a PyTorch .pt state_dict.")
    p_st2pt.add_argument("input", help="Input .safetensors path.")
    p_st2pt.add_argument("output", help="Output .pt path.")
    p_st2pt.add_argument("--wrap-key", default=None, help="Optional outer dict key wrapping the state_dict.")
    p_st2pt.set_defaults(func=_cmd_st2pt)

    p_insp = sub.add_parser("inspect", help="Inspect a .pt, .safetensors, .npy, or .npz file.")
    p_insp.add_argument("input", help="Input file path.")
    p_insp.add_argument("--key", default=None, help="Optional dict key for .pt checkpoints.")
    p_insp.add_argument("--allow-pickle", action="store_true", help="Pass weights_only=False for .pt files.")
    p_insp.set_defaults(func=_cmd_inspect)

    p_pack = sub.add_parser("pack-dir", help="Pack .npy/.npz files or directories into one .safetensors file.")
    p_pack.add_argument("inputs", nargs="+", help="Input .npy/.npz files or directories.")
    p_pack.add_argument("-o", "--output", required=True, help="Output .safetensors path.")
    p_pack.add_argument("--prefix-key", action="store_true", help="Always prefix .npz keys with '<stem>.'.")
    p_pack.add_argument("--no-prefix", action="store_true", help="Never prefix .npz keys with '<stem>.'.")
    p_pack.add_argument(
        "--max-bytes",
        type=int,
        default=1 << 30,
        help="Maximum individual and cumulative uncompressed bytes read (default: 1 GiB).",
    )
    p_pack.set_defaults(func=_cmd_pack_dir)

    p_ver = sub.add_parser("verify-pair", help="Compare two .safetensors files and report max abs diff.")
    p_ver.add_argument("file_a", help="First .safetensors file.")
    p_ver.add_argument("file_b", help="Second .safetensors file.")
    p_ver.add_argument("--atol", type=float, default=None, help="Fail (exit 1) if any tensor exceeds this max abs diff.")
    p_ver.add_argument("--allow-dtype-mismatch", action="store_true", help="Compare decoded values even if dtypes differ.")
    p_ver.set_defaults(func=_cmd_verify_pair)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
