#!/usr/bin/env python3
"""Inspect, graft MTP layers (blk.40.*), and strip built-in engram tables
(per_layer_token_embd.weight) on Qwen4-35B-A3B GGUF variants.

Examples:
  # Inspect one or more GGUF files
  python tools/qwen4-gguf/qwen4_gguf_tool.py inspect model.gguf --hash-mtp

  # Graft updated MTP in place from Hugging Face (auto-matches target MTP precision)
  python tools/qwen4-gguf/qwen4_gguf_tool.py graft-mtp model.gguf --from-hf auto

  # Graft updated MTP in place from a local donor GGUF
  python tools/qwen4-gguf/qwen4_gguf_tool.py graft-mtp model.gguf --from-local donor.gguf --backup old_mtp.bin

  # Upgrade MTP precision (e.g. Q4_K -> Q8_0) and strip engram in one pass via staging drive
  python tools/qwen4-gguf/qwen4_gguf_tool.py graft-mtp model.gguf --from-hf Q8_0 --strip-engram --in-place --staging-dir D:\\

  # Strip built-in engram table (per_layer_token_embd.weight) in place via staging drive
  python tools/qwen4-gguf/qwen4_gguf_tool.py strip-engram model.gguf --in-place --staging-dir D:\\
"""

import argparse
import ctypes
import hashlib
import os
import shutil
import struct
import sys
import tempfile
import urllib.request
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

DEFAULT_HF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
DEFAULT_MTP_PREFIX = "blk.40."
ENGRAM_TENSOR = "per_layer_token_embd.weight"
CHUNK_SIZE = 64 << 20
HDR_INIT_READ = 16 << 20

# GGUF KV scalar byte sizes by value type ID
KV_FIXED_SIZES = {
    0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
    10: 8, 11: 8, 12: 8,
}

GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4",
    41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3",
}

HF_STANDALONE_MTP = {
    "Q4_K": "MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf",
    "Q5_K": "MTP/mtp-Qwen4-35B-A3B-Q5_K.gguf",
    "Q6_K": "MTP/mtp-Qwen4-35B-A3B-Q6_K.gguf",
    "Q8_0": "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
    "BF16": "MTP/mtp-Qwen4-35B-A3B-BF16.gguf",
}


def fmt_bytes(n: int) -> str:
    return f"{n:,} B ({n / 1e9:.2f} GB / {n / (1 << 30):.2f} GiB)"


def type_name(ttype: int) -> str:
    return GGML_TYPE_NAMES.get(ttype, f"TYPE_{ttype}")


def pad_up(n: int, align: int) -> int:
    return n + (-n) % align


@dataclass
class TensorInfo:
    name: str
    dims: Tuple[int, ...]
    ttype: int
    offset: int          # relative to data_offset
    size: int            # padded span in source file
    abs_offset: int      # absolute offset in source file
    raw_entry_start: int # byte offset in header buffer
    raw_entry_end: int   # byte offset in header buffer


@dataclass
class GGUFInfo:
    source: str
    file_size: int
    version: int
    n_tensors: int
    n_kv: int
    alignment: int
    kv_end: int
    header_end: int
    data_offset: int
    header_bytes: bytes
    meta: Dict[str, object]
    tensors: List[TensorInfo]

    @property
    def by_name(self) -> Dict[str, TensorInfo]:
        return {t.name: t for t in self.tensors}


def _parse_gguf_header(
    buf: bytes,
    file_size: int,
    source: str,
    keep_header_bytes: bool = True,
) -> Optional[GGUFInfo]:
    """Parse a GGUF header from buf. Returns None if buf is truncated before header_end."""
    if len(buf) < 24:
        return None
    if buf[:4] != b"GGUF":
        raise ValueError(f"{source}: not a GGUF file (magic={buf[:4]!r})")
    ver, nt, nkv = struct.unpack_from("<IQQ", buf, 4)
    if ver not in (2, 3):
        raise ValueError(f"{source}: unsupported GGUF version {ver}")

    def need(pos: int, size: int) -> bool:
        return pos + size <= len(buf)

    def skip(p: int, t: int) -> Optional[int]:
        if t in KV_FIXED_SIZES:
            sz = KV_FIXED_SIZES[t]
            return p + sz if need(p, sz) else None
        if t == 8:
            if not need(p, 8):
                return None
            slen = struct.unpack_from("<Q", buf, p)[0]
            return p + 8 + slen if need(p + 8, slen) else None
        if t == 9:
            if not need(p, 12):
                return None
            et, n = struct.unpack_from("<IQ", buf, p)
            p += 12
            if et in KV_FIXED_SIZES:
                sz = n * KV_FIXED_SIZES[et]
                return p + sz if need(p, sz) else None
            for _ in range(n):
                p = skip(p, et)
                if p is None:
                    return None
            return p
        raise ValueError(f"{source}: unknown GGUF KV type {t}")

    def decode_meta_val(p: int, t: int) -> object:
        if t == 2:
            return struct.unpack_from("<H", buf, p)[0]
        if t == 4:
            return struct.unpack_from("<I", buf, p)[0]
        if t == 5:
            return struct.unpack_from("<i", buf, p)[0]
        if t == 7:
            return bool(buf[p])
        if t == 8:
            slen = struct.unpack_from("<Q", buf, p)[0]
            return buf[p + 8 : p + 8 + slen].decode("utf-8", "replace")
        if t == 10:
            return struct.unpack_from("<Q", buf, p)[0]
        return f"<type {t}>"

    wanted_keys = {
        "general.alignment",
        "general.architecture",
        "general.name",
        "general.file_type",
        "split.no",
        "split.count",
        "split.tensors.count",
    }

    p = 24
    align = 32
    meta: Dict[str, object] = {}
    for _ in range(nkv):
        if not need(p, 8):
            return None
        kl = struct.unpack_from("<Q", buf, p)[0]
        if not need(p + 8, kl + 4):
            return None
        key = buf[p + 8 : p + 8 + kl].decode("utf-8", "replace")
        t = struct.unpack_from("<I", buf, p + 8 + kl)[0]
        p += 12 + kl
        p0 = p
        p = skip(p, t)
        if p is None:
            return None
        if key == "general.alignment":
            align = struct.unpack_from("<I", buf, p0)[0]
        if (
            key in wanted_keys
            or key.endswith(".block_count")
            or key.endswith(".nextn_predict_layers")
            or "embedding_length_per_layer" in key
        ):
            meta[key] = decode_meta_val(p0, t)

    kv_end = p
    raw_tensors = []
    for _ in range(nt):
        entry_start = p
        if not need(p, 8):
            return None
        nl = struct.unpack_from("<Q", buf, p)[0]
        if not need(p + 8, nl + 4):
            return None
        name = buf[p + 8 : p + 8 + nl].decode("utf-8", "replace")
        p += 8 + nl
        nd = struct.unpack_from("<I", buf, p)[0]
        if not need(p + 4, 8 * nd + 12):
            return None
        p += 4
        dims = struct.unpack_from(f"<{nd}Q", buf, p)
        p += 8 * nd
        ttype = struct.unpack_from("<I", buf, p)[0]
        p += 4
        off = struct.unpack_from("<Q", buf, p)[0]
        p += 8
        raw_tensors.append((name, dims, ttype, off, entry_start, p))

    header_end = p
    data_offset = pad_up(header_end, align)

    tensors: List[TensorInfo] = []
    for i, (name, dims, ttype, off, es, ee) in enumerate(raw_tensors):
        if i + 1 < len(raw_tensors):
            nxt = raw_tensors[i + 1][3]
            if nxt < off:
                raise ValueError(
                    f"{source}: tensor table not in offset order at '{name}' ({off} > {nxt})"
                )
            sz = nxt - off
        else:
            if file_size < data_offset + off:
                raise ValueError(
                    f"{source}: file truncated before tensor '{name}' "
                    f"(file_size={file_size}, tensor_start={data_offset + off})"
                )
            sz = file_size - (data_offset + off)
        tensors.append(TensorInfo(name, dims, ttype, off, sz, data_offset + off, es, ee))

    return GGUFInfo(
        source=source,
        file_size=file_size,
        version=ver,
        n_tensors=nt,
        n_kv=nkv,
        alignment=align,
        kv_end=kv_end,
        header_end=header_end,
        data_offset=data_offset,
        header_bytes=bytes(buf[:header_end]) if keep_header_bytes else b"",
        meta=meta,
        tensors=tensors,
    )


def load_local_gguf(path: str, keep_header_bytes: bool = True) -> GGUFInfo:
    path = os.path.abspath(path)
    file_size = os.path.getsize(path)
    read_sz = min(file_size, HDR_INIT_READ)
    with open(path, "rb") as fh:
        buf = bytearray(fh.read(read_sz))
        while True:
            info = _parse_gguf_header(buf, file_size, path, keep_header_bytes=keep_header_bytes)
            if info is not None:
                return info
            if len(buf) >= file_size:
                raise ValueError(f"{path}: truncated GGUF header")
            more = fh.read(HDR_INIT_READ)
            if not more:
                raise ValueError(f"{path}: unexpected EOF while reading GGUF header")
            buf.extend(more)


class HFRemoteFile:
    """HTTP Range client for reading a GGUF header and tensor byte spans from Hugging Face."""

    def __init__(self, repo_id: str, path_in_repo: str, revision: str = "main"):
        self.repo_id = repo_id
        self.path_in_repo = path_in_repo
        self.revision = revision
        self._url: Optional[str] = None
        self._headers: Dict[str, str] = {}
        self._session = None
        self.file_size: int = 0
        self._init_client()

    def _init_client(self) -> None:
        try:
            from huggingface_hub import HfApi, hf_hub_url
            from huggingface_hub.utils import build_hf_headers, get_session

            self._url = hf_hub_url(self.repo_id, self.path_in_repo, revision=self.revision)
            self._headers = build_hf_headers()
            self._session = get_session()
            info = HfApi().get_paths_info(
                self.repo_id, [self.path_in_repo], revision=self.revision, expand=True
            )
            if not info:
                raise FileNotFoundError(
                    f"{self.repo_id}@{self.revision}: file not found: {self.path_in_repo}"
                )
            self.file_size = info[0].size
        except ImportError:
            self._url = (
                f"https://huggingface.co/{self.repo_id}/resolve/"
                f"{self.revision}/{self.path_in_repo}"
            )
            token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            if token:
                self._headers["Authorization"] = f"Bearer {token}"
            req = urllib.request.Request(
                self._url,
                headers={**self._headers, "Range": "bytes=0-0", "Accept-Encoding": "identity"},
            )
            with urllib.request.urlopen(req) as resp:
                cr = resp.headers.get("Content-Range", "")
                if "/" not in cr:
                    raise RuntimeError(f"Could not determine remote file size for {self._url}")
                self.file_size = int(cr.rsplit("/", 1)[1])

    def fetch_range(self, start: int, end: int, out_fh) -> int:
        """Download [start, end) into out_fh. Returns bytes written."""
        expected = end - start
        if expected <= 0:
            return 0
        headers = {
            **self._headers,
            "Range": f"bytes={start}-{end - 1}",
            "Accept-Encoding": "identity",
        }
        written = 0
        if self._session is not None:
            if callable(getattr(self._session, "stream", None)):
                cm = self._session.stream("GET", self._url, headers=headers, follow_redirects=True)
                iter_attr = "iter_raw"
            else:
                cm = self._session.get(self._url, headers=headers, stream=True)
                iter_attr = "iter_content"
            with cm as resp:
                resp.raise_for_status()
                if resp.status_code != 206:
                    raise RuntimeError(
                        f"{self.path_in_repo}: server ignored Range request (HTTP {resp.status_code})"
                    )
                for chunk in getattr(resp, iter_attr)(CHUNK_SIZE):
                    out_fh.write(chunk)
                    written += len(chunk)
        else:
            req = urllib.request.Request(self._url, headers=headers)
            with urllib.request.urlopen(req) as resp:
                if resp.status != 206:
                    raise RuntimeError(
                        f"{self.path_in_repo}: server ignored Range request (HTTP {resp.status})"
                    )
                while True:
                    chunk = resp.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    out_fh.write(chunk)
                    written += len(chunk)
        if written != expected:
            raise RuntimeError(
                f"{self.path_in_repo}: expected {expected} bytes for [{start}, {end}), got {written}"
            )
        return written

    def load_header(self) -> GGUFInfo:
        buf = bytearray()
        pos = 0
        while pos < self.file_size:
            end = min(self.file_size, pos + HDR_INIT_READ)
            with tempfile.SpooledTemporaryFile(max_size=HDR_INIT_READ) as tmp:
                self.fetch_range(pos, end, tmp)
                tmp.seek(0)
                buf.extend(tmp.read())
            pos = end
            info = _parse_gguf_header(
                buf, self.file_size, f"hf://{self.repo_id}/{self.path_in_repo}@{self.revision}",
                keep_header_bytes=False,
            )
            if info is not None:
                return info
        raise ValueError(f"hf://{self.repo_id}/{self.path_in_repo}: truncated GGUF header")


def sha256_span(path: str, start: int, length: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        fh.seek(start)
        rem = length
        while rem > 0:
            chunk = fh.read(min(CHUNK_SIZE, rem))
            if not chunk:
                raise EOFError(f"{path}: unexpected EOF while hashing [{start}, {start + length})")
            h.update(chunk)
            rem -= len(chunk)
    return h.hexdigest()


def sha256_file(path: str) -> str:
    return sha256_span(path, 0, os.path.getsize(path))


def get_mtp_tensors(info: GGUFInfo, prefix: str) -> Tuple[List[TensorInfo], bool]:
    idxs = [i for i, t in enumerate(info.tensors) if t.name.startswith(prefix)]
    if not idxs:
        return [], False
    contiguous = idxs == list(range(idxs[0], idxs[-1] + 1))
    return [info.tensors[i] for i in idxs], contiguous


def detect_mtp_precision(mtp_tensors: Sequence[TensorInfo]) -> Optional[str]:
    """Detect the dominant quantized precision of blk.40.* (Q4_K, Q5_K, Q6_K, Q8_0, BF16)."""
    # Use the main expert weight tensor first, then fall back to most common quantized 2D+ weight
    for t in mtp_tensors:
        if t.name.endswith(".ffn_gate_exps.weight") or t.name.endswith(".attn_q.weight"):
            name = type_name(t.ttype)
            if name in HF_STANDALONE_MTP:
                return name
    counts = Counter(type_name(t.ttype) for t in mtp_tensors if type_name(t.ttype) in HF_STANDALONE_MTP)
    return counts.most_common(1)[0][0] if counts else None


def mtp_layout_signature(mtp_tensors: Sequence[TensorInfo]) -> List[Tuple[str, int, int, Tuple[int, ...], int]]:
    base = mtp_tensors[0].offset
    return [(t.name, t.offset - base, t.size, t.dims, t.ttype) for t in mtp_tensors]


def find_ggml_base_lib(explicit_path: Optional[str] = None) -> Optional[str]:
    if explicit_path:
        return os.path.abspath(explicit_path)
    lib_names = ["ggml-base.dll"] if os.name == "nt" else ["libggml-base.so", "libggml-base.dylib"]
    script_dir = os.path.dirname(os.path.abspath(__file__))
    search_roots = [os.getcwd(), script_dir]
    # Walk up a few parents from script_dir to catch repo/build/bin
    cur = script_dir
    for _ in range(4):
        cur = os.path.dirname(cur)
        search_roots.append(cur)
    for root in search_roots:
        for sub in ("build/bin", "build/bin/Release", "build/src", "bin", "."):
            for name in lib_names:
                cand = os.path.join(root, sub, name)
                if os.path.isfile(cand):
                    return os.path.abspath(cand)
    return None


def validate_with_ggml_cpp(gguf_path: str, expected_nt: int, expected_nkv: int, ggml_lib: Optional[str]) -> bool:
    """Validate GGUF via compiled C++ gguf_init_from_file if ggml-base is available."""
    lib_path = find_ggml_base_lib(ggml_lib)
    if not lib_path:
        return False
    lib_dir = os.path.dirname(lib_path)
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(lib_dir)
    lib = ctypes.CDLL(lib_path)

    class GgufInitParams(ctypes.Structure):
        _fields_ = [("no_alloc", ctypes.c_bool), ("ctx", ctypes.c_void_p)]

    lib.gguf_init_from_file.argtypes = [ctypes.c_char_p, GgufInitParams]
    lib.gguf_init_from_file.restype = ctypes.c_void_p
    lib.gguf_get_n_tensors.argtypes = [ctypes.c_void_p]
    lib.gguf_get_n_tensors.restype = ctypes.c_int64
    lib.gguf_get_n_kv.argtypes = [ctypes.c_void_p]
    lib.gguf_get_n_kv.restype = ctypes.c_int64
    lib.gguf_free.argtypes = [ctypes.c_void_p]

    ctx = lib.gguf_init_from_file(os.path.abspath(gguf_path).encode("utf-8"), GgufInitParams(True, None))
    if not ctx:
        raise RuntimeError(f"C++ gguf_init_from_file rejected {gguf_path}")
    try:
        nt = lib.gguf_get_n_tensors(ctx)
        nkv = lib.gguf_get_n_kv(ctx)
        if nt != expected_nt or nkv != expected_nkv:
            raise RuntimeError(
                f"C++ gguf_init_from_file mismatch on {gguf_path}: "
                f"got nt={nt}, nkv={nkv}; expected nt={expected_nt}, nkv={expected_nkv}"
            )
    finally:
        lib.gguf_free(ctx)
    return True


def check_free_space(path_or_dir: str, needed_bytes: int, label: str) -> None:
    target_dir = path_or_dir if os.path.isdir(path_or_dir) else os.path.dirname(os.path.abspath(path_or_dir))
    free = shutil.disk_usage(target_dir).free
    if free < needed_bytes:
        raise SystemExit(
            f"Not enough free space in {label} ({target_dir}): "
            f"need {fmt_bytes(needed_bytes)}, only {fmt_bytes(free)} free. "
            f"Pass --staging-dir <other_drive_dir> or --output <other_drive_file>."
        )


def same_volume(path_a: str, path_b: str) -> bool:
    da = os.path.splitdrive(os.path.abspath(path_a))[0].lower()
    db = os.path.splitdrive(os.path.abspath(path_b))[0].lower()
    if os.name == "nt":
        return da == db
    return os.stat(os.path.dirname(os.path.abspath(path_a))).st_dev == os.stat(
        os.path.dirname(os.path.abspath(path_b))
    ).st_dev


def build_repacked_gguf(
    target: GGUFInfo,
    out_path: str,
    drop_names: Sequence[str],
    replace_tensors: Dict[str, Tuple[TensorInfo, Callable[[], Tuple[str, int, int]]]],
    ggml_lib: Optional[str] = None,
) -> str:
    """Rebuild GGUF to out_path, dropping drop_names and replacing any tensors in replace_tensors.

    replace_tensors maps tensor_name -> (donor_TensorInfo, source_locator_fn) where
    source_locator_fn() returns (local_file_path, abs_start, raw_len).
    Returns full SHA-256 of out_path after read-back verification.
    """
    drop_set = set(drop_names)
    align = target.alignment

    # Build new tensor table and copy plan
    plan: List[Tuple[str, str, int, int, int]] = []  # (name, src_path, abs_off, raw_len, pad_len)
    new_hdr = bytearray()
    new_hdr += target.header_bytes[:8]

    kept_entries: List[Tuple[TensorInfo, int, int]] = []  # (info, new_ttype, new_offset)
    running_off = 0
    for t in target.tensors:
        if t.name in drop_set:
            continue
        if t.name in replace_tensors:
            dt, locator = replace_tensors[t.name]
            if dt.dims != t.dims:
                raise ValueError(
                    f"Shape mismatch on '{t.name}': target={t.dims} vs donor={dt.dims}"
                )
            src_path, abs_off, raw_len = locator()
            padded = pad_up(raw_len, align)
            kept_entries.append((t, dt.ttype, running_off))
            plan.append((t.name, src_path, abs_off, raw_len, padded - raw_len))
            running_off += padded
        else:
            padded = pad_up(t.size, align)
            kept_entries.append((t, t.ttype, running_off))
            plan.append((t.name, target.source, t.abs_offset, t.size, padded - t.size))
            running_off += padded

    new_nt = len(kept_entries)
    new_hdr += struct.pack("<QQ", new_nt, target.n_kv)
    new_hdr += target.header_bytes[24 : target.kv_end]

    for t, new_ttype, new_off in kept_entries:
        # Original tensor entry ends with: uint32 ttype (4 B) + uint64 offset (8 B)
        new_hdr += target.header_bytes[t.raw_entry_start : t.raw_entry_end - 12]
        new_hdr += struct.pack("<IQ", new_ttype, new_off)

    new_hend = len(new_hdr)
    new_hdr += b"\x00" * ((-new_hend) % align)
    new_data_offset = len(new_hdr)
    expected_out_size = new_data_offset + running_off

    # Coalesce adjacent contiguous reads from the same file for high throughput
    merged_ops: List[Tuple[str, int, int, int]] = []  # (src_path, src_off, length, zero_pad)
    for _, src_path, abs_off, raw_len, zpad in plan:
        if (
            merged_ops
            and merged_ops[-1][0] == src_path
            and merged_ops[-1][3] == 0
            and merged_ops[-1][1] + merged_ops[-1][2] == abs_off
        ):
            p0, o0, l0, _ = merged_ops[-1]
            merged_ops[-1] = (p0, o0, l0 + raw_len, zpad)
        else:
            merged_ops.append((src_path, abs_off, raw_len, zpad))

    print(f"Writing repacked GGUF -> {out_path}")
    print(f"  tensors: {target.n_tensors} -> {new_nt}, expected size: {fmt_bytes(expected_out_size)}")

    h_expected = hashlib.sha256()
    h_expected.update(new_hdr)
    open_files: Dict[str, object] = {}
    try:
        with open(out_path, "wb") as fout:
            fout.write(new_hdr)
            for src_path, src_off, length, zpad in merged_ops:
                fh = open_files.get(src_path)
                if fh is None:
                    fh = open(src_path, "rb")
                    open_files[src_path] = fh
                fh.seek(src_off)
                rem = length
                while rem > 0:
                    chunk = fh.read(min(CHUNK_SIZE, rem))
                    if not chunk:
                        raise EOFError(f"{src_path}: unexpected EOF at offset {src_off}")
                    fout.write(chunk)
                    h_expected.update(chunk)
                    rem -= len(chunk)
                if zpad:
                    zeros = b"\x00" * zpad
                    fout.write(zeros)
                    h_expected.update(zeros)
            fout.flush()
            os.fsync(fout.fileno())
    finally:
        for fh in open_files.values():
            fh.close()

    got_size = os.path.getsize(out_path)
    if got_size != expected_out_size:
        raise RuntimeError(f"Output size mismatch: got {got_size}, expected {expected_out_size}")

    # Verify with pure-Python parser + optional C++ gguf_init_from_file + full read-back SHA-256
    parsed = load_local_gguf(out_path, keep_header_bytes=False)
    if parsed.n_tensors != new_nt or parsed.n_kv != target.n_kv:
        raise RuntimeError("Parsed output header tensor/KV count mismatch")
    if parsed.data_offset != new_data_offset:
        raise RuntimeError("Parsed output data_offset mismatch")
    for name in drop_set:
        if name in parsed.by_name:
            raise RuntimeError(f"Dropped tensor '{name}' still present in output")

    cpp_ok = validate_with_ggml_cpp(out_path, new_nt, target.n_kv, ggml_lib)
    print(f"  C++ gguf_init_from_file check: {'PASSED' if cpp_ok else 'skipped (ggml-base not found)'}")

    print("  Verifying full read-back SHA-256...")
    got_sha = sha256_file(out_path)
    exp_sha = h_expected.hexdigest()
    if got_sha != exp_sha:
        raise RuntimeError(f"Read-back SHA-256 mismatch on {out_path}: {got_sha} != {exp_sha}")
    print(f"  Verified SHA-256: {got_sha}")
    return got_sha


def replace_target_from_staging(
    staging_path: str,
    target_path: str,
    expected_sha: str,
    expected_nt: int,
    expected_nkv: int,
    ggml_lib: Optional[str] = None,
) -> None:
    """Safely replace target_path from verified staging_path and clean up staging_path."""
    target_path = os.path.abspath(target_path)
    staging_path = os.path.abspath(staging_path)
    expected_size = os.path.getsize(staging_path)

    if same_volume(staging_path, target_path):
        os.replace(staging_path, target_path)
        print(f"Atomically replaced {target_path}")
        return

    # Cross-volume swap: verified staging stays intact until final copy on target volume passes SHA-256
    print(f"Swapping verified staging file -> {target_path} (cross-volume)...")
    os.remove(target_path)
    with open(staging_path, "rb") as fs, open(target_path, "wb") as fd:
        while True:
            chunk = fs.read(CHUNK_SIZE)
            if not chunk:
                break
            fd.write(chunk)
        fd.flush()
        os.fsync(fd.fileno())

    if os.path.getsize(target_path) != expected_size:
        raise RuntimeError(
            f"Final file size mismatch on {target_path}! Verified staging kept at {staging_path}"
        )
    print("  Re-verifying full SHA-256 on target drive...")
    got_sha = sha256_file(target_path)
    if got_sha != expected_sha:
        raise RuntimeError(
            f"Final SHA-256 mismatch on {target_path}! Verified staging kept at {staging_path}"
        )
    validate_with_ggml_cpp(target_path, expected_nt, expected_nkv, ggml_lib)
    os.remove(staging_path)
    print(f"  Verified final file on target drive (SHA-256 {got_sha}) and removed staging file.")


def cmd_inspect(args: argparse.Namespace) -> None:
    for path in args.files:
        info = load_local_gguf(path, keep_header_bytes=False)
        print(f"=== {info.source} ===")
        print(f"  size:       {fmt_bytes(info.file_size)}")
        print(
            f"  gguf:       v{info.version}, tensors={info.n_tensors}, kv={info.n_kv}, "
            f"align={info.alignment}, data_offset={info.data_offset}"
        )
        for k in sorted(info.meta):
            print(f"  kv.{k}: {info.meta[k]}")

        ple = info.by_name.get(ENGRAM_TENSOR)
        if ple:
            print(
                f"  engram:     PRESENT ({ple.name}: {type_name(ple.ttype)}, dims={ple.dims}, "
                f"abs_off={ple.abs_offset}, size={fmt_bytes(ple.size)})"
            )
        else:
            print(f"  engram:     absent ({ENGRAM_TENSOR} not in this file)")

        mtp, contig = get_mtp_tensors(info, args.mtp_prefix)
        if mtp:
            span_lo = mtp[0].abs_offset
            span_hi = mtp[-1].abs_offset + mtp[-1].size
            total_mtp = sum(t.size for t in mtp)
            prec = detect_mtp_precision(mtp) or "mixed/unknown"
            type_counts = ", ".join(
                f"{type_name(k)}:{v}" for k, v in sorted(Counter(t.ttype for t in mtp).items())
            )
            print(
                f"  mtp ({args.mtp_prefix}*): {len(mtp)} tensors, precision={prec} ({type_counts}), "
                f"contiguous={contig}"
            )
            print(
                f"              span=[{span_lo}..{span_hi}) ({fmt_bytes(total_mtp)})"
            )
            if args.hash_mtp:
                if contig:
                    h = sha256_span(info.source, span_lo, span_hi - span_lo)
                    print(f"              sha256={h}")
                else:
                    h = hashlib.sha256()
                    with open(info.source, "rb") as fh:
                        for t in mtp:
                            fh.seek(t.abs_offset)
                            rem = t.size
                            while rem > 0:
                                c = fh.read(min(CHUNK_SIZE, rem))
                                h.update(c)
                                rem -= len(c)
                    print(f"              concatenated sha256={h.hexdigest()}")
        else:
            print(f"  mtp ({args.mtp_prefix}*): absent")


def cmd_graft_mtp(args: argparse.Namespace) -> None:
    target = load_local_gguf(args.target, keep_header_bytes=True)
    t_mtp, t_contig = get_mtp_tensors(target, args.mtp_prefix)
    if not t_mtp:
        raise SystemExit(f"{target.source}: no '{args.mtp_prefix}*' tensors found")

    t_prec = detect_mtp_precision(t_mtp)
    print(
        f"Target: {target.source} ({fmt_bytes(target.file_size)}, "
        f"{len(t_mtp)} MTP tensors, precision={t_prec}, contiguous={t_contig})"
    )

    drop_names = [ENGRAM_TENSOR] if args.strip_engram and ENGRAM_TENSOR in target.by_name else []
    if args.strip_engram and not drop_names:
        print(f"Note: --strip-engram requested, but '{ENGRAM_TENSOR}' is already absent.")

    # Resolve donor metadata (local or Hugging Face)
    hf_remote: Optional[HFRemoteFile] = None
    if args.from_local:
        if args.verify_donor_sha256:
            print("Verifying local donor SHA-256...")
            got = sha256_file(args.from_local)
            if got.lower() != args.verify_donor_sha256.lower():
                raise SystemExit(
                    f"Donor SHA-256 mismatch: got {got}, expected {args.verify_donor_sha256}"
                )
            print(f"  Donor SHA-256 OK: {got}")
        donor = load_local_gguf(args.from_local, keep_header_bytes=False)
    else:
        if args.from_hf:
            prec_choice = t_prec if args.from_hf.lower() == "auto" else args.from_hf.upper()
            if prec_choice not in HF_STANDALONE_MTP:
                raise SystemExit(
                    f"Cannot resolve HF standalone MTP for precision '{prec_choice}'. "
                    f"Choose one of: {', '.join(HF_STANDALONE_MTP)} or pass --from-hf-file."
                )
            repo_path = HF_STANDALONE_MTP[prec_choice]
        else:
            repo_path = args.from_hf_file
        print(f"Fetching remote header: hf://{args.hf_repo}/{repo_path}@{args.hf_rev}")
        hf_remote = HFRemoteFile(args.hf_repo, repo_path, revision=args.hf_rev)
        donor = hf_remote.load_header()

    d_mtp, d_contig = get_mtp_tensors(donor, args.mtp_prefix)
    if not d_mtp:
        raise SystemExit(f"{donor.source}: no '{args.mtp_prefix}*' tensors found")

    d_prec = detect_mtp_precision(d_mtp)
    print(
        f"Donor:  {donor.source} ({len(d_mtp)} MTP tensors, precision={d_prec}, contiguous={d_contig})"
    )

    t_names = {t.name for t in t_mtp}
    d_names = {t.name for t in d_mtp}
    if t_names != d_names:
        raise SystemExit(
            f"MTP tensor name mismatch! "
            f"only_in_target={sorted(t_names - d_names)}, only_in_donor={sorted(d_names - t_names)}"
        )
    d_map = {t.name: t for t in d_mtp}
    for t in t_mtp:
        if t.dims != d_map[t.name].dims:
            raise SystemExit(
                f"MTP shape mismatch on '{t.name}': target={t.dims} vs donor={d_map[t.name].dims}"
            )

    can_inplace_fast = (
        t_contig
        and d_contig
        and target.alignment == donor.alignment
        and mtp_layout_signature(t_mtp) == mtp_layout_signature(d_mtp)
        and not args.output
        and not drop_names
        and not args.force_rebuild
    )

    if can_inplace_fast:
        t_lo = t_mtp[0].abs_offset
        t_hi = t_mtp[-1].abs_offset + t_mtp[-1].size
        d_lo = d_mtp[0].abs_offset
        d_hi = d_mtp[-1].abs_offset + d_mtp[-1].size
        span = t_hi - t_lo
        assert span == d_hi - d_lo
        print(
            f"Mode: FAST IN-PLACE PATCH (exact {len(t_mtp)}-tensor layout match, {fmt_bytes(span)})"
        )
        print(f"  target range: [{t_lo} .. {t_hi})")
        print(f"  donor range:  [{d_lo} .. {d_hi})")
        if args.dry_run:
            print("Dry run complete; no files modified.")
            return

        if args.backup:
            check_free_space(args.backup, span, "backup location")
            print(f"Backing up old MTP span -> {args.backup}")
            h_old = hashlib.sha256()
            with open(target.source, "rb") as fs, open(args.backup, "wb") as fb:
                fs.seek(t_lo)
                rem = span
                while rem > 0:
                    c = fs.read(min(CHUNK_SIZE, rem))
                    fb.write(c)
                    h_old.update(c)
                    rem -= len(c)
                fb.flush()
                os.fsync(fb.fileno())
            if sha256_file(args.backup) != h_old.hexdigest():
                raise RuntimeError("Backup read-back verification failed; aborting before write.")
            print(f"  Backup verified (SHA-256 {h_old.hexdigest()})")

        hdr_sha_before = hashlib.sha256(target.header_bytes).hexdigest()

        if hf_remote is not None:
            tmp_dir = args.staging_dir or os.path.dirname(target.source)
            check_free_space(tmp_dir, span, "temp download directory")
            with tempfile.TemporaryFile(dir=tmp_dir) as tmp:
                print(f"Downloading {fmt_bytes(span)} from Hugging Face...")
                hf_remote.fetch_range(d_lo, d_hi, tmp)
                tmp.seek(0)
                h_new = hashlib.sha256()
                with open(target.source, "r+b") as fd:
                    fd.seek(t_lo)
                    rem = span
                    while rem > 0:
                        c = tmp.read(min(CHUNK_SIZE, rem))
                        if not c:
                            raise EOFError("Unexpected EOF reading downloaded MTP temp file")
                        fd.write(c)
                        h_new.update(c)
                        rem -= len(c)
                    fd.flush()
                    os.fsync(fd.fileno())
                expected_mtp_sha = h_new.hexdigest()
        else:
            print(f"Patching {fmt_bytes(span)} from local donor...")
            h_new = hashlib.sha256()
            with open(donor.source, "rb") as fs, open(target.source, "r+b") as fd:
                fs.seek(d_lo)
                fd.seek(t_lo)
                rem = span
                while rem > 0:
                    c = fs.read(min(CHUNK_SIZE, rem))
                    if not c:
                        raise EOFError("Unexpected EOF reading local donor")
                    fd.write(c)
                    h_new.update(c)
                    rem -= len(c)
                fd.flush()
                os.fsync(fd.fileno())
            expected_mtp_sha = h_new.hexdigest()

        # Verify read-back, file size, and unchanged header
        after = load_local_gguf(target.source, keep_header_bytes=True)
        if after.file_size != target.file_size:
            raise RuntimeError("File size changed unexpectedly after in-place patch!")
        if hashlib.sha256(after.header_bytes).hexdigest() != hdr_sha_before:
            raise RuntimeError("Header bytes changed unexpectedly after in-place patch!")
        rb_sha = sha256_span(target.source, t_lo, span)
        if rb_sha != expected_mtp_sha:
            raise RuntimeError(f"Read-back SHA-256 mismatch: {rb_sha} != {expected_mtp_sha}")
        cpp_ok = validate_with_ggml_cpp(target.source, target.n_tensors, target.n_kv, args.ggml_lib)
        print(f"In-place MTP patch complete and verified!")
        print(f"  new blk.40 SHA-256: {rb_sha}")
        print(f"  C++ gguf_init_from_file: {'PASSED' if cpp_ok else 'skipped (ggml-base not found)'}")
        return

    # Full rebuild mode (precision change, --strip-engram, non-contiguous MTP, or --output)
    if not args.output and not args.in_place:
        raise SystemExit(
            "MTP layout differs from target (or --strip-engram was requested), so a full GGUF rebuild is needed.\n"
            "Pass either --output <new.gguf> OR --in-place [--staging-dir <dir>]."
        )

    out_est = target.file_size - sum(target.by_name[n].size for n in drop_names)
    out_est += sum(pad_up(d_map[t.name].size, target.alignment) - pad_up(t.size, target.alignment) for t in t_mtp)
    print(f"Mode: FULL GGUF REBUILD (estimated output size: {fmt_bytes(out_est)})")
    if drop_names:
        print(f"  dropping tensors: {', '.join(drop_names)}")
    if args.dry_run:
        print("Dry run complete; no files modified.")
        return

    staging_dir = args.staging_dir or os.path.dirname(os.path.abspath(args.output or target.source))
    os.makedirs(staging_dir, exist_ok=True)
    if args.output:
        out_path = os.path.abspath(args.output)
        if os.path.exists(out_path) and not args.overwrite:
            raise SystemExit(f"Output already exists: {out_path} (pass --overwrite to replace)")
        check_free_space(out_path, out_est, "output directory")
    else:
        check_free_space(staging_dir, out_est, "staging directory")
        out_path = os.path.join(staging_dir, f"._tmp_qwen4_{os.getpid()}_{os.path.basename(target.source)}")

    # If donor is remote, download ONLY the blk.40.* tensor bytes into a temporary file
    tmp_donor_path: Optional[str] = None
    try:
        donor_offsets: Dict[str, Tuple[str, int, int]] = {}
        if hf_remote is not None:
            mtp_dl_bytes = sum(t.size for t in d_mtp)
            dl_dir = args.staging_dir or tempfile.gettempdir()
            check_free_space(dl_dir, mtp_dl_bytes, "MTP download temp directory")
            fd_tmp, tmp_donor_path = tempfile.mkstemp(prefix="qwen4_mtp_dl_", suffix=".bin", dir=dl_dir)
            os.close(fd_tmp)
            print(f"Downloading {fmt_bytes(mtp_dl_bytes)} of donor MTP tensors from Hugging Face...")
            with open(tmp_donor_path, "wb") as ftmp:
                if d_contig:
                    base_abs = d_mtp[0].abs_offset
                    hf_remote.fetch_range(base_abs, d_mtp[-1].abs_offset + d_mtp[-1].size, ftmp)
                    for dt in d_mtp:
                        donor_offsets[dt.name] = (tmp_donor_path, dt.abs_offset - base_abs, dt.size)
                else:
                    cur = 0
                    for dt in d_mtp:
                        hf_remote.fetch_range(dt.abs_offset, dt.abs_offset + dt.size, ftmp)
                        donor_offsets[dt.name] = (tmp_donor_path, cur, dt.size)
                        cur += dt.size
                ftmp.flush()
                os.fsync(ftmp.fileno())
        else:
            for dt in d_mtp:
                donor_offsets[dt.name] = (donor.source, dt.abs_offset, dt.size)

        replace_map = {
            dt.name: (dt, (lambda p=donor_offsets[dt.name]: p))
            for dt in d_mtp
        }
        out_sha = build_repacked_gguf(
            target, out_path, drop_names=drop_names, replace_tensors=replace_map, ggml_lib=args.ggml_lib
        )
        if args.in_place:
            replace_target_from_staging(
                out_path,
                target.source,
                expected_sha=out_sha,
                expected_nt=target.n_tensors - len(drop_names),
                expected_nkv=target.n_kv,
                ggml_lib=args.ggml_lib,
            )
    finally:
        if tmp_donor_path and os.path.exists(tmp_donor_path):
            os.remove(tmp_donor_path)


def cmd_strip_engram(args: argparse.Namespace) -> None:
    target = load_local_gguf(args.target, keep_header_bytes=True)
    drop_names = list(dict.fromkeys(args.tensor or [ENGRAM_TENSOR]))

    present = [n for n in drop_names if n in target.by_name]
    missing = [n for n in drop_names if n not in target.by_name]
    if missing:
        print(f"Note: tensor(s) not present in {target.source}: {', '.join(missing)}")
    if not present:
        print("Nothing to strip; file is already clean.")
        return

    saved = sum(target.by_name[n].size for n in present)
    out_est = target.file_size - saved
    print(f"Target:   {target.source} ({fmt_bytes(target.file_size)}, {target.n_tensors} tensors)")
    for n in present:
        t = target.by_name[n]
        print(f"  strip:  {t.name} ({type_name(t.ttype)}, dims={t.dims}, {fmt_bytes(t.size)})")
    print(f"Result:   ~{fmt_bytes(out_est)} (saves {fmt_bytes(saved)})")

    if args.dry_run:
        print("Dry run complete; no files modified.")
        return

    if not args.output and not args.in_place:
        raise SystemExit("Pass either --output <new.gguf> OR --in-place [--staging-dir <dir>].")

    if args.output:
        out_path = os.path.abspath(args.output)
        if os.path.exists(out_path) and not args.overwrite:
            raise SystemExit(f"Output already exists: {out_path} (pass --overwrite to replace)")
        check_free_space(out_path, out_est, "output directory")
        build_repacked_gguf(target, out_path, drop_names=present, replace_tensors={}, ggml_lib=args.ggml_lib)
        return

    staging_dir = args.staging_dir or os.path.dirname(target.source)
    os.makedirs(staging_dir, exist_ok=True)
    check_free_space(staging_dir, out_est, "staging directory")
    stage_path = os.path.join(staging_dir, f"._tmp_strip_{os.getpid()}_{os.path.basename(target.source)}")
    out_sha = build_repacked_gguf(
        target, stage_path, drop_names=present, replace_tensors={}, ggml_lib=args.ggml_lib
    )
    replace_target_from_staging(
        stage_path,
        target.source,
        expected_sha=out_sha,
        expected_nt=target.n_tensors - len(present),
        expected_nkv=target.n_kv,
        ggml_lib=args.ggml_lib,
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Inspect, graft MTP layers, and strip engram tables on Qwen4-35B-A3B GGUF variants."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect GGUF metadata, built-in engram, and MTP layer.")
    p_ins.add_argument("files", nargs="+", help="GGUF file(s) to inspect")
    p_ins.add_argument("--mtp-prefix", default=DEFAULT_MTP_PREFIX, help="MTP tensor prefix (default: blk.40.)")
    p_ins.add_argument("--hash-mtp", action="store_true", help="Compute SHA-256 of the MTP tensor span")
    p_ins.set_defaults(func=cmd_inspect)

    p_gr = sub.add_parser("graft-mtp", help="Graft updated MTP (blk.40.*) into a Qwen4 GGUF variant.")
    p_gr.add_argument("target", help="Target GGUF file")
    src_grp = p_gr.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--from-local", help="Local donor GGUF (full model or standalone MTP GGUF)")
    src_grp.add_argument(
        "--from-hf",
        help="Fetch standalone MTP from HF: auto, Q4_K, Q5_K, Q6_K, Q8_0, or BF16",
    )
    src_grp.add_argument("--from-hf-file", help="Specific file path inside --hf-repo to fetch MTP from")
    p_gr.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help=f"HF repo (default: {DEFAULT_HF_REPO})")
    p_gr.add_argument("--hf-rev", default="main", help="HF git revision (default: main)")
    p_gr.add_argument("--verify-donor-sha256", help="Optional expected full SHA-256 of --from-local donor")
    p_gr.add_argument("--backup", help="Save old MTP bytes to this path before fast in-place patch")
    p_gr.add_argument("--output", help="Write rebuilt GGUF to a new path (keeps target untouched)")
    p_gr.add_argument("--in-place", action="store_true", help="Replace target in place when rebuilding")
    p_gr.add_argument("--staging-dir", help="Temp staging directory for rebuilds or HF downloads (e.g. D:\\)")
    p_gr.add_argument("--strip-engram", action="store_true", help="Also strip per_layer_token_embd.weight")
    p_gr.add_argument("--force-rebuild", action="store_true", help="Force full rebuild instead of in-place patch")
    p_gr.add_argument("--overwrite", action="store_true", help="Overwrite existing --output file")
    p_gr.add_argument("--mtp-prefix", default=DEFAULT_MTP_PREFIX, help="MTP tensor prefix (default: blk.40.)")
    p_gr.add_argument("--ggml-lib", help="Optional path to ggml-base.dll / libggml-base.so for C++ check")
    p_gr.add_argument("--dry-run", action="store_true", help="Inspect and verify plan without writing")
    p_gr.set_defaults(func=cmd_graft_mtp)

    p_st = sub.add_parser("strip-engram", help="Remove per_layer_token_embd.weight (or custom tensors) from a GGUF.")
    p_st.add_argument("target", help="Target GGUF file")
    p_st.add_argument(
        "--tensor",
        action="append",
        help=f"Tensor name to strip (repeatable; default: {ENGRAM_TENSOR})",
    )
    out_grp = p_st.add_mutually_exclusive_group()
    out_grp.add_argument("--output", help="Write stripped GGUF to a new path (keeps target untouched)")
    out_grp.add_argument("--in-place", action="store_true", help="Replace target in place via staging file")
    p_st.add_argument("--staging-dir", help="Temp staging directory for --in-place (e.g. D:\\)")
    p_st.add_argument("--overwrite", action="store_true", help="Overwrite existing --output file")
    p_st.add_argument("--ggml-lib", help="Optional path to ggml-base.dll / libggml-base.so for C++ check")
    p_st.add_argument("--dry-run", action="store_true", help="Show size savings without writing")
    p_st.set_defaults(func=cmd_strip_engram)

    return ap


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
