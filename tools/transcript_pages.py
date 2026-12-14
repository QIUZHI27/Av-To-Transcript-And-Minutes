"""按块索引普通 JSON 数组。索引可丢弃，原始快照始终能用 json.load 读取。"""
import hashlib
import json

if __package__:
    from . import run_state as state
else:
    import run_state as state

BLOCK = 128
INDEX_NAME = "pages.json"


def _encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def normalize(rows, field):
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("转写段列表结构无效")
    if field == "lines":
        return rows
    return [{"spk": None, "spk_name": None, "start_ms": s.get("start_ms") or 0,
             "end_ms": s.get("end_ms") or 0, "text": s.get("text") or ""} for s in rows]


def save(folder, payload):
    """写一份可直接使用的 JSON，同时记录段落区间字节位置和各块校验值。"""
    field = "lines" if payload.get("lines") else "segments"
    rows = payload.get(field) or []
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("转写段列表结构无效")
    path = folder / "result.json"
    if len(rows) <= BLOCK:
        raw = _encode(payload)
        with state.atomic_output(path) as out:
            out.write(raw)
        return _digest(raw), None

    meta = {key: value for key, value in payload.items() if key != field}
    blocks = []
    digest = hashlib.sha256()
    with state.atomic_output(path) as out:
        def emit(data):
            out.write(data)
            digest.update(data)

        emit(_encode(meta)[:-1] + (b"," if meta else b"") + _encode(field) + b":[")
        for start in range(0, len(rows), BLOCK):
            if start:
                emit(b",")
            raw = _encode(rows[start:start + BLOCK])[1:-1]
            blocks.append([out.tell(), len(raw), _digest(raw)])
            emit(raw)
        emit(b"]}")
        size = out.tell()

    index = {"version": 1, "field": field, "block": BLOCK, "blocks": blocks,
             "total": len(rows), "size": size, "result_hash": digest.hexdigest(),
             "speakers": payload.get("speakers"), "overlaps": payload.get("overlaps") or []}
    encoded = _encode(index)
    with state.atomic_output(folder / INDEX_NAME) as out:
        out.write(encoded)
    return digest.hexdigest(), _digest(encoded)


def read_page(path, job, offset, limit):
    """索引缺失或损坏时让调用方走完整快照。正文损坏时拒绝返回错误片段。"""
    if not job.get("pages_hash"):
        return None
    try:
        raw = path.with_name(INDEX_NAME).read_bytes()
    except FileNotFoundError:
        return None
    if _digest(raw) != job["pages_hash"]:
        return None
    index = json.loads(raw)
    if index.get("version") != 1 or index["result_hash"] != job["result_hash"]:
        return None
    total, width = index["total"], index["block"]
    stop = min(total, offset + limit)
    page = []
    with path.open("rb") as stream:
        if stream.seek(0, 2) != index["size"]:
            raise ValueError("转写快照长度异常，请重新提交")
        for number in range(offset // width, (stop + width - 1) // width):
            pos, size, signature = index["blocks"][number]
            stream.seek(pos)
            chunk = stream.read(size)
            if _digest(chunk) != signature:
                raise ValueError("转写段校验失败，请重新提交")
            rows = json.loads(b"[" + chunk + b"]")
            base = number * width
            page.extend(rows[max(0, offset - base):stop - base])
    return normalize(page, index["field"]), total, index["speakers"], index["overlaps"]
