"""Source ownership, output signatures and non-destructive transcript edits."""
import hashlib
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import tempfile


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_state(path):
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except (ValueError, FileNotFoundError):
        return {}


@contextmanager
def atomic_output(path, *, text=False):
    """每个写入者独占同目录临时文件，异常时保持原件完整。"""
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp",
                                         mode="w" if text else "wb", encoding="utf-8" if text else None)
    tmp = Path(stream.name)
    try:
        with stream:
            yield stream
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, payload):
    with atomic_output(path, text=True) as stream:
        json.dump(payload, stream, ensure_ascii=False)


def workspace(media, root, mode):
    """Keep foreign, pre-upgrade and replaced inputs in their original directories."""
    identity = digest([os.path.normcase(str(media.resolve())), file_hash(media), mode])
    for parent in (root, root / ("source-" + identity[:20])):
        folder = parent / media.stem
        marker = folder / ".av-source.json"
        if folder.is_symlink():
            raise RuntimeError(f"输出子目录是符号链接，拒绝写入 {folder}")
        if read_state(marker).get("id") == identity:
            return parent, identity
        if not folder.exists() or not any(folder.iterdir()):
            folder.mkdir(parents=True, exist_ok=True)
            with marker.open("x", encoding="utf-8") as f:
                json.dump({"id": identity}, f)
            return parent, identity
    raise RuntimeError(f"无法确认输出目录归属，已保留原文件 {folder}")


def review_key(extra):
    """只让启用了新版短答复核的识别缓存和出稿记录失效。"""
    return ["short-turns-v3", extra] if "--review-short-turns" in extra else extra


def job_key(opts):
    keys = ("threshold", "diarize_engine", "hotwords", "names", "engine", "dict_hash",
            "split_channels", "no_diarize", "low_conf_mark", "raw_transcript", "flat")
    args = iter(opts.get("extra") or [])
    extra = []
    for tok in args:
        if tok in ("--align-engine", "--max-line", "--min-dur", "--max-cps"):
            next(args, None)
        else:
            extra.append(tok)
    layout = "meeting-origins-v2" if opts.get("meeting") or opts.get("split_channels") else "formal-doc"
    return digest([{k: opts.get(k) for k in keys}, review_key(extra), opts.get("corrections"), layout])


def alignment_key(opts):
    return digest([opts.get(k) for k in ("align_engine", "max_line", "min_dur", "max_cps")])


def corrections(path, inline):
    rules = {}
    if path:
        for row in Path(path).read_text(encoding="utf-8-sig").splitlines():
            if row.strip() and not row.lstrip().startswith("#") and "=>" in row:
                a, b = row.split("=>", 1)
                if a.strip() and b.strip():
                    rules[a.strip()] = b.strip()
    for item in (inline or "").replace("；", ",").replace(";", ",").split(","):
        if "=>" in item:
            a, b = item.split("=>", 1)
            if a.strip() and b.strip():
                rules[a.strip()] = b.strip()
    # 与 FunASR 显式替换相同，长词优先，同长度保留输入顺序。
    return sorted(rules.items(), key=lambda pair: -len(pair[0]))


def correct(payload, rules):
    if not rules:
        return payload
    for group in ("lines", "segments", "sentences", None):
        for row in (payload.get(group) or []) if group else [payload]:
            if isinstance(row.get("text"), str):
                for wrong, right in rules:
                    row["text"] = row["text"].replace(wrong, right)
    return payload


def publish_flat(src, dst):
    """先复制到目标卷，成功后原子替换。保留工作区原稿。"""
    with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def require_cuda():
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(f"PyTorch {torch.__version__} 无可用 CUDA 设备")
        torch.ones(1, device="cuda:0").item()
        return {"device": "cuda:0", "gpu": torch.cuda.get_device_name(0),
                "torch": str(torch.__version__)}
    except Exception as exc:
        raise RuntimeError(f"GPU 检查失败，已停止。请检查显卡驱动、显存和 CUDA 版 PyTorch。{exc}") from exc
