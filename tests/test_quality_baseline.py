#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""合成素材回归基线：用带标注的素材守住"转得准"而不只是"跑得通"。

与 test_pipeline_e2e.py 的分工：
  e2e           —— 验管道接通（产物齐不齐、退出码、幂等）
  本脚本        —— 验质量（DER 说人对不对、CER 说字对不对、overlaps 说抢话抓没抓到）

素材由 scripts/make_fixtures.py 生成（音频不入库，见 .gitignore）。缺素材时
自动调生成脚本；环境不支持（非 Windows / 无 ffmpeg）则整体跳过并返回 0，
不阻塞 CI 的 Linux runner。

用法：
  python tests/test_quality_baseline.py              # 跑全部基线
  python tests/test_quality_baseline.py --no-generate  # 不自动补素材，缺了就跳过
  python tests/test_quality_baseline.py --der-max 0.25 # 自定义 DER 门槛
  python tests/test_quality_baseline.py --strict --compare-overlap  # 追加两组同轮抢话对照

判定门槛（本机实测值留了余量）：
  DER ≤ 0.25   双人清晰对话，实测 0.10-0.14；放到 0.25 抗模型小版本波动
  CER ≤ 0.30   TTS 素材本身无错字，但标点/数字写法差异会吃掉一部分，实测 0.05-0.15
"""
import argparse
import json
import math
import re
import subprocess
import sys
import unicodedata
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FIXTURES = ROOT / ".tmp" / "fixtures"
MAKE_FIXTURES = ROOT / "scripts" / "make_fixtures.py"

fails = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'} {name} {detail if not cond else ''}")
    if not cond:
        fails.append(name)


def ensure_fixtures(auto=True, only=None, compare=False):
    """只检查所选任务需要的素材。环境不支持可以跳过，生成失败必须报错。"""
    groups = {"dialog": ["dialog.wav", "dialog.wav.ref.json"],
              "overlap": ["overlap.wav"], "single": ["single.wav"]}
    need = {key: names for key, names in groups.items() if only in (None, key)}
    if compare and only == "overlap":
        need["dialog"] = ["dialog.wav"]
    for group, names in need.items():
        files = [FIXTURES / name for name in names]
        if any(p.exists() and (not p.is_file() or not p.stat().st_size) for p in files):
            raise ValueError(f"{group} 素材为空或类型不符")
        if all(p.is_file() for p in files):
            continue
        if not auto:
            print(f"[跳过] 缺少 {group} 素材，且指定了 --no-generate")
            return False
        from scripts.make_fixtures import check_env
        ok, reason = check_env()
        if not ok:
            print(f"[跳过] {reason}")
            return False
        print(f"[准备] 生成 {group} 素材…")
        r = subprocess.run([sys.executable, str(MAKE_FIXTURES), "--out", str(FIXTURES), "--only", group],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
        if r.returncode or not all(p.is_file() and p.stat().st_size for p in files):
            raise ValueError(f"{group} 生成失败或产物不全（exit={r.returncode}）{r.stderr[-500:]}")
    return True


def norm_text(s):
    """CER 比对口径：去标点空白、全半角归一、英文小写。
    TTS 输出与实际转写的差异主要在标点和数字写法，不算识别错误。"""
    s = unicodedata.normalize("NFKC", s or "").lower()
    return re.sub(r"[\s\W_]+", "", s, flags=re.UNICODE)


def edit_distance(a, b):
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref, hyp):
    r, h = norm_text(ref), norm_text(hyp)
    if not r:
        return None
    return edit_distance(r, h) / len(r)


def der(ref_segs, hyp_segs):
    """与报告共用标准 DER。缺依赖时明确未评估，避免近似值被当作已达标。"""
    from benchmark_quality import der_from_segments
    score, detail = der_from_segments(ref_segs, hyp_segs)
    if score is None:
        print(f"  DER 未评估：{detail['reason']}")
    return score


def run_pipeline(media: Path, extra=()):
    """基线始终本地重跑，不受机器默认引擎或旧目录影响。"""
    from benchmark_quality import run_pipeline as predict
    try:
        payload = predict(media, extra, meeting=False)
        print(f"  引擎={payload['_engine']} 设备={payload['_runtime']['device']}")
        return payload
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        print(f"  [管线失败] {exc}")
        return None


def test_dialog_der(der_max):
    print("[1] 双人对话：说话人分离质量（DER）")
    media = FIXTURES / "dialog.wav"
    ref_path = FIXTURES / "dialog.wav.ref.json"
    payload = run_pipeline(media, ["--meeting", "--diarize-engine", "pyannote", "--num-speakers", "2"])
    check("管线产出结构化结果", isinstance(payload, dict) and bool(payload))
    if not isinstance(payload, dict) or not payload:
        return

    check("结果结构版本受支持", payload.get("schema_version") == 1, payload.get("schema_version"))
    lines = payload.get("lines") or []
    check("lines 非空", bool(lines), f"line 数={len(lines)}")

    hyp_segs = [{"start_ms": line["start_ms"], "end_ms": line["end_ms"], "spk": line["spk"]}
                for line in lines]
    ref_segs = json.loads(ref_path.read_text(encoding="utf-8"))["speakers"]
    check("参考和输出均有有效的说话人与时间区间", bool(ref_segs) and all(
        s.get("spk") is not None and 0 <= s["start_ms"] < s["end_ms"] < math.inf for s in ref_segs + hyp_segs))
    got_spk = len({s["spk"] for s in hyp_segs if s["spk"] is not None})
    check("参考和识别结果均为 2 个说话人", len({s["spk"] for s in ref_segs}) == got_spk == 2, f"实得 {got_spk}")

    d = der(ref_segs, hyp_segs)
    print(f"  DER={d}")
    check(f"DER ≤ {der_max}", d is not None and 0 <= d <= der_max, f"DER={d}")

    # 文本正确性：TTS 原文里的关键数字必须出现（转写质量的最低底线）。
    # 中文数字与阿拉伯数字的写法差异不算识别错误：云端引擎会把"百分之十五"
    # 规范成"15%"这类写法，
    # 因此断言按数值语义比对，而不是只认字面读法。
    text = "".join(l.get("text", "") for l in lines)
    for kw, numeric in (("百分之十五", "15"), ("百分之二十三", "23"), ("库存周转率", None)):
        ok = norm_text(kw) in norm_text(text)
        if numeric:
            ok = ok or re.search(rf"(?<![\d.]){numeric}\s*%", unicodedata.normalize("NFKC", text))
        check(f"含关键词「{kw}」", ok, text[:60])


def overlap_duration(intervals, duration_ms):
    """只累计合成素材可能重叠的部分（第二人从 1.5 秒开始），避免重复计时。"""
    total, covered = 0, 1500
    for span in sorted(intervals, key=lambda s: s["start_ms"]):
        start, end = span["start_ms"], span["end_ms"]
        if not 0 <= start < end <= duration_ms:
            raise ValueError(f"无效重叠区间 {span}")
        total += max(0, end - max(start, covered))
        covered = max(covered, end)
    return total


def test_overlap(compare=False):
    print("[2] 抢话素材：重叠检测")
    media = FIXTURES / "overlap.wav"
    flags = ["--meeting", "--diarize-engine", "pyannote"]
    if compare:
        flags.append("--reconcile-overlap")
    payload = run_pipeline(media, flags)
    if not payload:
        check("管线产出结构化结果", False, "找不到转写结果 json")
        return
    lines = payload.get("lines") or []
    check("抢话素材有实际转写", any(norm_text(line.get("text")) for line in lines))
    ov = payload.get("overlaps") or []
    check("检测到重叠区间", bool(ov), f"overlaps={len(ov)}")
    with wave.open(str(media), "rb") as wav:
        duration_ms = math.ceil(wav.getnframes() * 1000 / wav.getframerate())
    total = overlap_duration(ov, duration_ms)
    check("去重后的重叠总时长 > 1s", total > 1000, f"{total}ms")
    if compare:
        from scripts.make_fixtures import DIALOG, OVERLAP_LINES
        import tempfile

        compare_review(payload, OVERLAP_LINES)
        # 在同一段抢话前加四轮分人对话，检查有独立声纹证据时能否去重。
        # 只拼接已生成的 PCM 帧，不重采样，原素材和参考文件保持不变。
        with tempfile.TemporaryDirectory() as tmp:
            combined = Path(tmp) / "conversation.wav"
            with wave.open(str(combined), "wb") as out:
                out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                for part in (FIXTURES / "dialog.wav", media):
                    with wave.open(str(part), "rb") as wav:
                        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                            check("合成素材须为 16kHz 单声道 PCM16", False)
                            return
                        if part == media:
                            out.writeframes(bytes(16000 * 2 * 2))
                        out.writeframes(wav.readframes(wav.getnframes()))
            print("  附加对照：先对话，再抢话")
            longer = run_pipeline(combined, flags)
            if longer:
                compare_review(longer, DIALOG + OVERLAP_LINES)
            else:
                check("带上下文的抢话转写", False)
        print("  两条音频均为长句交叠，短插话召回率未评估。短回复与反对意见另用带标注的文本回归。")


def compare_review(payload, reference):
    from benchmark_quality import cpwer, overlap_metrics
    # 两版共用同一份分离与识别，避免 Demucs 的随机平移干扰比较。
    lines = payload["lines"]
    original = [dict(s, text=s.get("unreviewed_text", s["text"])) for s in lines]
    ref = [{"spk": who, "text": text} for who, text in reference]
    stats = payload["_runtime"].get("overlap_review", {})
    print(f"  抢话校对 {stats}")
    check("对齐使用 CUDA 且有时间戳", stats.get("device") in ("cuda", "cuda:0")
          and stats.get("aligned", 0) > 0 and not stats.get("fallback"))
    before, after = cpwer(ref, original), cpwer(ref, lines)
    dupe = [overlap_metrics([], rows)["duplicate_units"] for rows in (original, lines)]
    if None in (before, after, *dupe) or not any(norm_text(s.get("text")) for s in lines):
        check("抢话对照有可比较的转写和指标", False)
        return
    print(f"  抢话 cpWER={before:.4f} → {after:.4f}，重复字数={dupe[0]} → {dupe[1]}")
    check("抢话归属和重复均未退化", after <= before and dupe[1] <= dupe[0])


def test_single_cer(cer_max):
    print("[3] 单人素材：字错误率（CER）")
    media = FIXTURES / "single.wav"
    payload = run_pipeline(media, ["--no-diarize"])
    if not payload:
        check("管线产出结构化结果", False, "找不到转写结果 json")
        return
    # --no-diarize 走整段识别路径，结果在顶层 text；分离路径才有 lines。
    # 两条路都要能取到文本，否则回归会因为布局差异误判转写为空。
    lines = payload.get("lines") or []
    hyp = "".join(l.get("text", "") for l in lines) if lines else (payload.get("text") or "")
    from scripts.make_fixtures import SINGLE_TEXT
    c = cer(SINGLE_TEXT, hyp)
    print(f"  CER={c}")
    check(f"CER ≤ {cer_max}", c is not None and c <= cer_max, f"CER={c}  hyp={hyp[:50]}")
    check("转写非空", bool(norm_text(hyp)), repr(hyp[:30]))


def main():
    fails.clear()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="合成素材质量回归基线")
    ap.add_argument("--no-generate", action="store_true", help="缺素材时不自动生成")
    ap.add_argument("--strict", action="store_true", help="缺少合成素材时非零退出")
    ap.add_argument("--compare-overlap", action="store_true", help="同一轮转写对比抢话校对前后的按人字错率与重复字数")
    ap.add_argument("--der-max", type=float, default=0.25, help="DER 上限（默认 0.25）")
    ap.add_argument("--cer-max", type=float, default=0.30, help="CER 上限（默认 0.30）")
    ap.add_argument("--only", choices=["dialog", "overlap", "single"], help="只跑某一组")
    args = ap.parse_args()

    if any(not math.isfinite(value) or value < 0 for value in (args.der_max, args.cer_max)):
        ap.error("DER / CER 上限必须是非负有限数")
    if args.compare_overlap and args.only not in (None, "overlap"):
        ap.error("--compare-overlap 需要运行 overlap 组")
    try:
        ready = ensure_fixtures(auto=not args.no_generate, only=args.only, compare=args.compare_overlap)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"FAIL：{exc}")
        return 1
    if not ready:
        if args.strict:
            print("FAIL：严格模式需要完整合成素材")
            return 1
        print("SKIP：素材不可用（环境不支持或未生成），本次不判失败")
        return 0

    tasks = {"dialog": lambda: test_dialog_der(args.der_max),
             "overlap": lambda: test_overlap(args.compare_overlap),
             "single": lambda: test_single_cer(args.cer_max)}
    for name, fn in tasks.items():
        if args.only and args.only != name:
            continue
        try:
            fn()
        except (OSError, ValueError, KeyError, TypeError, wave.Error, EOFError) as exc:
            check(f"{name} 数据可评估", False, f"{type(exc).__name__}: {exc}")

    print()
    if fails:
        print(f"FAILED ({len(fails)}): {', '.join(fails)}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
