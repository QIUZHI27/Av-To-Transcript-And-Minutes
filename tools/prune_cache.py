#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""prune_cache.py — 清理管线缓冲（转写缓存与中间音频）的过期/超量内容。

为什么需要这一层：`separated_out/<stem>/` 下每份素材会留 `人声.wav`（111 分钟约
1.2 GB）与 `转写结果_*.json`。这些是「命中缓存不重转」的载体，不能盲目删——
但此前只有显式 `--clean` 才清理，批量跑几十个素材就是几十 GB 堆积（2026-12-05 确认）。

淘汰只影响重跑成本，不影响正确性：缓存键已含源文件指纹（`_source_fp`），
删掉后重跑会重新识别，结果与不删时一致。

两条淘汰轴，任一满足即删：
  年龄  —— 目录内最新文件比 N 天前更旧
  容量  —— 总量超过上限时，按最旧优先删到限额以下

只删「可重建的中间产物」，永不删成稿（`会议原文-*` / `转写文稿-*` / `会议纪要-*`）。

跑法：
  python tools/prune_cache.py <输出目录>                    # 按默认 30 天 / 无限容量
  python tools/prune_cache.py <输出目录> --max-age 7 --dry-run
  python tools/prune_cache.py <输出目录> --max-size 20G
  python tools/prune_cache.py --selftest
"""
import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

# 可删除的中间产物：文件名精确匹配。成稿一律不在其中。
PRUNABLE_NAMES = {
    "人声.wav", "背景音.wav", "人声_转写用.wav",
    "人声_转写用.json", "人声_转写用.srt", "_asr_job.json",
}
# 带配置后缀的缓存文件：转写结果_pyannote_扩展xxxx.json 等
PRUNABLE_PATTERNS = (
    re.compile(r"^转写结果.*\.json$"),
    re.compile(r"^\.asr_partial_.*\.json$"),
    re.compile(r"^\.names_used$"),
)
STAGED_MEDIA = re.compile(
    r"\.av-media-[a-z0-9_]{8}\.(?:wav|m4a|mp3|flac|opus|ogg|ac3|eac3|mka|mp4|mkv|mov|avi|webm|flv|ts|wmv|m4v|3gp|mpg|mpeg)",
    re.IGNORECASE)

SIZE_UNITS = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}


def parse_size(text):
    """'20G' / '500M' / '1024' → 字节数。非法时抛 ValueError。"""
    s = (text or "").strip().upper()
    if not s:
        raise ValueError("容量不能为空")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([KMGT]?)", s)
    if not m:
        raise ValueError(f"无法解析的容量：{text}（示例：20G / 500M / 1024）")
    num, unit = float(m.group(1)), m.group(2)
    return int(num * SIZE_UNITS.get(unit, 1))


def is_prunable(path):
    """是否属于可删除的中间产物类别（只按文件名判，不看是否存在）。

    存在性与大小由调用方 stat，这里不管——分开判的好处是这条规则可以被单测
    直接用假路径验证，不必先造文件。
    """
    name = Path(path).name
    if name in PRUNABLE_NAMES:
        return True
    return any(p.match(name) for p in PRUNABLE_PATTERNS)


def _owned(folder):
    try:
        marker = json.loads((folder / ".av-source.json").read_text(encoding="utf-8"))
        return isinstance(marker, dict) and bool(re.fullmatch("[0-9a-f]{64}", str(marker.get("id"))))
    except (OSError, ValueError):
        return False


def _folders(root):
    for sub in sorted(root.iterdir()):
        if not sub.is_dir() or sub.is_symlink() or sub.resolve().parent != root:
            continue
        yield sub
        if re.fullmatch("source-[0-9a-f]{20}", sub.name):
            for child in sorted(sub.iterdir()):
                if (child.is_dir() and not child.is_symlink() and child.resolve().parent == sub
                        and _owned(child)):
                    yield child


def scan(out_dir, now=None):
    """扫描输出目录，返回每个素材子目录的统计：[{dir, files:[(path,size,mtime)], bytes, newest}]。

    扫描一级目录和带来源标记的隔离工作区，不跟随目录链接。
    """
    root = Path(out_dir).resolve()
    now = time.time() if now is None else now
    if not root.is_dir():
        return []
    result = []
    for sub in _folders(root):
        files = []
        for f in sub.iterdir():
            staged = STAGED_MEDIA.fullmatch(f.name)
            if not (staged or is_prunable(f)) or f.is_symlink() or not f.is_file():
                continue
            try:
                st = f.stat()
            except OSError:
                continue
            if staged and (now - st.st_mtime < 86400 or not _owned(sub)):
                continue
            files.append((f, st.st_size, st.st_mtime))
        if not files:
            continue
        result.append({
            "dir": sub,
            "files": files,
            "bytes": sum(s for _, s, _ in files),
            "newest": max(m for _, _, m in files),
        })
    return result


def plan_prune(out_dir, max_age_days=None, max_size=None, now=None):
    """算出该删哪些文件，返回 (to_delete, keep_bytes)。

    年龄淘汰与容量淘汰取并集；容量淘汰按「整目录最旧优先」删，
    避免同一素材的音频与 JSON 一半留一半删（留半份没有复用价值）。
    """
    now = now if now is not None else time.time()
    entries = scan(out_dir, now)
    doomed = []

    if max_age_days is not None and max_age_days >= 0:
        cutoff = now - max_age_days * 86400
        for e in entries:
            if e["newest"] < cutoff:
                doomed.append(e)
    doomed_dirs = {e["dir"] for e in doomed}

    remaining = [e for e in entries if e["dir"] not in doomed_dirs]
    total = sum(e["bytes"] for e in remaining)
    if max_size is not None and total > max_size:
        for e in sorted(remaining, key=lambda x: x["newest"]):   # 最旧优先
            if total <= max_size:
                break
            doomed.append(e)
            total -= e["bytes"]

    files = [f for e in doomed for f, _, _ in e["files"]]
    return files, total


def prune(out_dir, max_age_days=None, max_size=None, dry_run=False, log=print):
    """执行淘汰。返回 {deleted_files, freed_bytes, kept_bytes, dry_run}。"""
    files, kept = plan_prune(out_dir, max_age_days, max_size)
    freed = 0
    deleted = 0
    for f in files:
        try:
            size = f.stat().st_size
            if dry_run:
                freed += size
                deleted += 1
            else:
                f.unlink()
                freed += size
                deleted += 1
        except OSError as exc:
            log(f"[warn] 删除失败 {f.name}：{type(exc).__name__}")
    verb = "将删除" if dry_run else "已删除"
    log(f"[缓存清理] {verb} {deleted} 个文件，释放 {freed / (1 << 20):.1f} MB，"
        f"保留 {kept / (1 << 20):.1f} MB")
    return {"deleted_files": deleted, "freed_bytes": freed,
            "kept_bytes": kept, "dry_run": dry_run}


def selftest():
    import tempfile
    ok = fail = 0

    def check(name, cond, detail=""):
        nonlocal ok, fail
        if cond:
            ok += 1
            print(f"  PASS {name}")
        else:
            fail += 1
            print(f"  FAIL {name} {detail}")

    check("容量 G", parse_size("20G") == 20 * (1 << 30))
    check("容量 M", parse_size("500M") == 500 * (1 << 20))
    check("容量裸数字", parse_size("1024") == 1024)
    check("容量小数", parse_size("1.5G") == int(1.5 * (1 << 30)))
    for invalid in ("", "   ", "abc", "-1G", "5GB", "1.2.3M"):
        try:
            parse_size(invalid)
        except ValueError as exc:
            check(f"非法容量 {invalid!r} 报错", "容量" in str(exc), exc)
        else:
            check(f"非法容量 {invalid!r} 报错", False)

    check("人声可删", is_prunable(Path("人声.wav")))
    check("转写结果可删", is_prunable(Path("转写结果_pyannote_扩展e0a4cf.json")))
    check("成稿不可删", not is_prunable(Path("会议原文-x.md")))
    check("纪要不可删", not is_prunable(Path("会议纪要-x.docx")))
    check("用户音频不可删", not is_prunable(Path("录音.m4a")))

    with tempfile.TemporaryDirectory(prefix="old_cache_") as td:
        root = Path(td)
        old_dir = root / "old"; old_dir.mkdir()
        new_dir = root / "new"; new_dir.mkdir()
        (old_dir / "人声.wav").write_bytes(b"x" * 1000)
        (old_dir / "转写结果_a.json").write_bytes(b"x" * 1000)
        (old_dir / "会议原文-old.md").write_text("成稿", encoding="utf-8")
        (new_dir / "人声.wav").write_bytes(b"x" * 500)

        now = time.time()
        past = now - 40 * 86400
        for f in old_dir.iterdir():
            import os
            os.utime(f, (past, past))

        # 年龄淘汰：只删旧目录的中间件，不碰成稿
        expected = {old_dir / "人声.wav", old_dir / "转写结果_a.json"}
        files, kept = plan_prune(root, max_age_days=30, now=now)
        check("年龄淘汰仅命中旧中间件", len(files) == 2 and set(files) == expected and kept == 500, files)

        files2, kept = plan_prune(root, max_size=1200, now=now)
        check("容量淘汰按完整路径选择旧缓存", len(files2) == 2 and set(files2) == expected, files2)
        check("容量淘汰后只留新缓存", kept == 500, str(kept))

        def snapshot():
            return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}

        before = snapshot()
        preview = prune(root, max_age_days=30, dry_run=True, log=lambda *_: None)
        check("dry-run 不更改任何文件", snapshot() == before)
        check("预览准确", preview == {"deleted_files": 2, "freed_bytes": 2000,
                                     "kept_bytes": 500, "dry_run": True}, preview)
        res = prune(root, max_age_days=30, log=lambda *_: None)
        check("仅删除旧缓存，保留成稿和新文件", snapshot() == {
            old_dir / "会议原文-old.md": "成稿".encode(), new_dir / "人声.wav": b"x" * 500})
        check("实删与预览相符", res == dict(preview, dry_run=False), res)

        nested = root / ("source-" + "a" * 20) / "demo"
        nested.mkdir(parents=True)
        (nested / ".av-source.json").write_text(json.dumps({"id": "a" * 64}))
        staged = nested / ".av-media-abc12345.mp4"
        staged.touch()
        foreign = old_dir / staged.name
        foreign.touch()
        os.utime(foreign, (past, past))
        files, _ = plan_prune(root, max_size=0, now=now)
        check("容量为零时仍保护新暂存文件", files == [new_dir / "人声.wav"], files)
        os.utime(staged, (past, past))
        files, _ = plan_prune(root, max_age_days=30, now=now)
        check("仅清理归属明确的过期暂存", files == [staged] and foreign.exists(), files)

    print(f"\n合计：PASS {ok} / FAIL {fail}")
    return 0 if fail == 0 else 1


def main():
    ap = argparse.ArgumentParser(description="清理管线缓冲（转写缓存与中间音频），不碰成稿")
    ap.add_argument("out_dir", nargs="?", help="管线输出目录（含 <stem>/ 子目录）")
    ap.add_argument("--max-age", type=float, default=None, metavar="DAYS",
                    help="超过 N 天的素材子目录整目录清理其中间件")
    ap.add_argument("--max-size", default=None, metavar="SIZE",
                    help="中间件总量上限（如 20G），超出按最旧优先删")
    ap.add_argument("--dry-run", action="store_true", help="只报告将删多少，不动文件")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(selftest())
    if not args.out_dir:
        ap.error("需要输出目录（或加 --selftest）")

    out = Path(args.out_dir)
    if not out.is_dir():
        sys.exit(f"目录不存在：{out}")
    max_size = parse_size(args.max_size) if args.max_size else None
    if args.max_age is None and max_size is None:
        ap.error("至少给 --max-age 或 --max-size 之一")
    res = prune(out, args.max_age, max_size, args.dry_run)
    sys.exit(0)


if __name__ == "__main__":
    main()
