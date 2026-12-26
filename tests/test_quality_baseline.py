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
  python tests/test_quality_baseline.py --strict --compare-overlap  # 追加长句对照及短插话
  python tests/test_quality_baseline.py --only short --short-separator <权重>  # 仅短插话和顺序对照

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


def ensure_fixtures(auto=True, only=None, compare=False, short=False, profile="default"):
    """只检查所选任务需要的素材。环境不支持可以跳过，生成失败必须报错。"""
    groups = {"dialog": ["dialog.wav", "dialog.wav.ref.json"],
              "overlap": ["overlap.wav"], "single": ["single.wav"]}
    if only == "short" or (only is None and (compare or short)):
        groups["short"] = ["short.wav", "short.wav.ref.json", "short_control.wav", "short_control.wav.ref.json"]
    need = {key: names for key, names in groups.items() if only in (None, key)}
    if compare and only == "overlap":
        need["dialog"] = ["dialog.wav"]
    for group, names in need.items():
        from scripts.make_fixtures import short_dir
        root = short_dir(FIXTURES, profile) if group == "short" else FIXTURES
        files = [root / name for name in names]
        if any(p.exists() and (not p.is_file() or not p.stat().st_size) for p in files):
            raise ValueError(f"{group} 素材为空或类型不符")
        if all(p.is_file() for p in files):
            continue
        if not auto:
            print(f"[跳过] 缺少 {group} 素材，且指定了 --no-generate")
            return False
        if group == "short":
            if any(p.exists() for p in files):
                raise ValueError("短插话素材不完整，不自动覆盖已有文件")
        else:
            from scripts.make_fixtures import check_env
            ok, reason = check_env()
            if not ok:
                print(f"[跳过] {reason}")
                return False
        print(f"[准备] 生成 {group} 素材…")
        cmd = [sys.executable, str(MAKE_FIXTURES), "--out", str(FIXTURES), "--only", group]
        if group == "short":
            cmd.extend(("--short-profile", profile))
        r = subprocess.run(cmd,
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


def run_pipeline(media: Path, extra=(), script_dir=None):
    """基线始终本地重跑，不受机器默认引擎或旧目录影响。"""
    from benchmark_quality import run_pipeline as predict
    try:
        payload = predict(media, extra, meeting=False, script_dir=script_dir)
        print(f"  引擎={payload['_engine']} 设备={payload['_runtime']['device']}")
        return payload
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        print(f"  [管线失败] {exc}")
        return None


def test_dialog_der(der_max, script_dir=None):
    print("[1] 双人对话：说话人分离质量（DER）")
    media = FIXTURES / "dialog.wav"
    ref_path = FIXTURES / "dialog.wav.ref.json"
    payload = run_pipeline(media, ["--meeting", "--diarize-engine", "pyannote", "--num-speakers", "2"], script_dir)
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


def test_overlap(compare=False, script_dir=None):
    print("[2] 抢话素材：重叠检测")
    media = FIXTURES / "overlap.wav"
    flags = ["--meeting", "--diarize-engine", "pyannote"]
    if compare:
        flags.append("--reconcile-overlap")
    payload = run_pipeline(media, flags, script_dir)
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
            longer = run_pipeline(combined, flags, script_dir)
            if longer:
                compare_review(longer, DIALOG + OVERLAP_LINES)
            else:
                check("带上下文的抢话转写", False)
        print("  两条均为长句交叠。短插话另用 --only short 的带标注音频评测。")


def _unreviewed(lines):
    return [dict(s, text=s.get("unreviewed_text", s["text"]), spk=s.get("unreviewed_spk", s["spk"]))
            for s in lines]


def _changed(payload):
    return [r for r in payload["lines"] if "unreviewed_text" in r or "unreviewed_spk" in r]


def check_turn_review(payload, enabled):
    runtime = payload["_runtime"]
    stats = runtime.get("overlap_review", {})
    recovery = stats.get("short_recovery", {})
    isolated = recovery.get("isolated", {})
    changed = _changed(payload)
    moved = sum("unreviewed_spk" in s for s in changed)
    device = runtime["device"]
    independent = moved or isolated.get("text_edits") or recovery.get("onsets") or recovery.get("duplicates")
    check("复核改动逐行可追溯且无降级",
          stats.get("modified") == len(changed) and not stats.get("fallback")
          and not recovery.get("fallback") and not recovery.get("aed_fallback")
          and not recovery.get("unresolved_ms")
          and all(s.get("unreviewed_text", s["text"]) != s["text"]
                  or s.get("unreviewed_spk", s["spk"]) != s["spk"] for s in changed))
    check("独立复核使用指定 GPU，未启用时不得换人",
          bool(isolated) == enabled and isolated.get("speaker_edits", 0) == moved
          and (not enabled or ({"speaker_edits", "text_edits"} <= isolated.keys()
                               and 0 <= recovery.get("modified", -1) <= len(changed)))
          and (not moved or isolated.get("speaker_devices") == [device] * 2)
          and (not independent or recovery.get("aed_device") == device))


def control_changes_ok(payload, before, after, enabled):
    """只有原本漏掉的目标被准确恢复才允许校对。不能用净增分抵销误改。"""
    changes = _changed(payload)
    if (payload.get("overlaps") or "unreviewed_overlaps" in payload or before["mapping"] != after["mapping"]
            or after["cpwer"] > before["cpwer"] or after["duplicate_units"] > before["duplicate_units"]
            or any(a["hit"] and not b["hit"] for a, b in zip(before["cases"], after["cases"]))):
        return False
    recovered = [b for a, b in zip(before["cases"], after["cases"]) if not a["hit"] and b["hit"]]
    if not enabled or not changes:
        return not changes and not recovered

    # 每次改动恰好归属一处恢复的目标，并且同一时段内该人的全部文字刚好组成该句。
    covered = 0
    for target in recovered:
        matches = [r for r in payload["lines"] if r["spk"] == after["mapping"][target["spk"]]
                   and r["start_ms"] < target["end_ms"] and r["end_ms"] > target["start_ms"]]
        edits = _changed({"lines": matches})
        if (not edits or any(r["start_ms"] < target["start_ms"] - 200 or r["end_ms"] > target["end_ms"] + 200
                             or not norm_text(r["text"]) for r in edits)
                or norm_text("".join(r["text"] for r in matches)) != norm_text(target["text"])):
            return False
        covered += len(edits)
    return covered == len(changes)


def compare_review(payload, reference):
    from benchmark_quality import cpwer, overlap_metrics
    # 两版共用同一份分离与识别，避免 Demucs 的随机平移干扰比较。
    lines = payload["lines"]
    original = _unreviewed(lines)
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


def read_short_fixture(control, profile="default"):
    """按逐句时长重建标注，检查场景、身份、时序和文件指纹，再读实际 PCM。"""
    import hashlib
    from scripts.make_fixtures import short_dir, short_spec, short_plan

    voices, _, _ = short_spec(profile)
    path = short_dir(FIXTURES, profile) / ("short_control.wav" if control else "short.wav")
    data = json.loads(path.with_suffix(".wav.ref.json").read_text(encoding="utf-8"))
    rows = data["speakers"]
    expected_profile = profile if profile in ("library", "sports") else None
    if (data["control"] is not control or data["voices"] != voices
            or data.get("short_profile") != expected_profile
            or data["audio_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError(f"{path.name} 和标注不匹配")
    expected = short_plan([s["end_ms"] - s["start_ms"] for s in rows], control, profile)
    for i, (s, plan) in enumerate(zip(rows, expected)):
        if not control and "case_id" in plan:
            duration = min(plan["end_ms"], rows[i-1]["end_ms"]) - plan["start_ms"]
            voiced = s["voiced_overlap_ms"]
            if type(voiced) is not int or voiced % 10 or not 80 <= voiced <= duration:
                raise ValueError("插话标注缺少有效的同时发声时长")
            plan["voiced_overlap_ms"] = voiced
        if s != plan:
            raise ValueError(f"{path.name} 第 {i+1} 段偏离插话方案")
    with wave.open(str(path), "rb") as wav:
        frames = (max(s["end_ms"] for s in rows) + 600) * 16
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) != (1, 2, 16000, frames):
            raise ValueError(f"{path.name} 需要与标注等长的 16 kHz 单声道 PCM16")
        pcm = bytearray(wav.readframes(frames))
        if len(pcm) != frames * 2:
            raise ValueError(f"{path.name} 音频被截断")
    return path, data, pcm


def verify_short_mix(control, mixed):
    """从顺序版独立重建混音。静音、换素材或只有标注重叠都不能过关。"""
    import torch

    if not torch.cuda.is_available():
        raise ValueError("短插话实测需要 CUDA")
    source, actual = [torch.frombuffer(item[2], dtype=torch.int16).to("cuda", torch.float32)
                      for item in (control, mixed)]
    rebuilt = torch.zeros_like(actual)
    for c, m in zip(control[1]["speakers"], mixed[1]["speakers"]):
        clip = source[c["start_ms"]*16:c["end_ms"]*16]
        a, b = m["start_ms"] * 16, m["end_ms"] * 16
        if len(clip) != b - a or clip.abs().max() < 100:
            raise ValueError("两版片段时长不同或存在静音")
        if "case_id" in m:
            clip_rms = clip.square().mean().sqrt()
            if abs(clip_rms / lead_rms - 10 ** (m["gain_db"] / 20)) > .01:
                raise ValueError("插话与主讲人的相对音量不符")
            both = torch.stack((rebuilt[a:b], clip)).unfold(1, 160, 160)
            rms = both.square().mean(-1).sqrt()
            active = (rms[0] > .1 * lead_rms) & (rms[1] > .1 * clip_rms)
            if abs(active.sum().item() * 10 - m["voiced_overlap_ms"]) > 10:
                raise ValueError(f"第 {m['case_id']} 处同时发声与标注不符")
        else:
            lead_rms = clip.square().mean().sqrt()
        rebuilt[a:b] += clip
    gain = actual.abs().max() / rebuilt.abs().max()
    if not (.1 < gain <= 2 and (rebuilt * gain - actual).abs().max() <= 6):
        raise ValueError("混音无法由顺序对照重建（含 PCM16 量化容差）")
    print(f"  混音与顺序对照逐采样核对通过，设备={actual.device}")


def score_short(data, payload, raw=False):
    from benchmark_quality import anchor_mapping, overlap_metrics, short_matches, timed_phrases

    rows = data["speakers"]
    targets = [s for s in rows if "case_id" in s]
    lines = payload["lines"]
    if raw:
        lines = _unreviewed(lines)
    mapping = anchor_mapping(rows, lines)
    if (len(mapping) != 2 or set(mapping.values()) != {s["spk"] for s in lines}
            or len(targets) != 12 or not all(0 <= s["start_ms"] < s["end_ms"] < math.inf for s in lines)):
        raise ValueError("缺少完整插话标注、有效时间戳或两个可独立确认的说话人")
    hits = short_matches(targets, lines, mapping)
    metrics = overlap_metrics(rows, lines)
    expected = (0, None) if data["control"] else (len(targets), sum(hits) / len(targets))
    if ((metrics["short_count"], metrics["short_recall"]) != expected
            or metrics["cpwer"] is None or metrics["duplicate_units"] is None):
        raise ValueError("插话数量或按人评分与标注不一致")
    phrases = list(timed_phrases(lines))
    cases = []
    for row, hit in zip(targets, hits):
        heard = [s["text"] for s in phrases if s["spk"] == mapping[row["spk"]]
                 and s["start_ms"] < row["end_ms"] and s["end_ms"] > row["start_ms"]]
        cases.append(dict(row, hit=hit, heard=heard))
    return dict(metrics, hits=sum(hits), cases=cases, mapping=mapping,
                audio_sha256=data["audio_sha256"], model=payload["engine"], device=payload["_runtime"]["device"])


def check_short_scores(control, before, after, enhanced):
    """按场景分开设下限，校对不得用新增命中抵消曾经正确的漏句。"""
    scores = (control, before, after)
    for name, result in zip(("顺序对照", "混音原始", "混音校对"), scores):
        print(f"  {name} 命中 {result['hits']}/12，cpWER={result['cpwer']:.2%}，重复字数={result['duplicate_units']}")
    for c, a, b in zip(*(s["cases"] for s in scores)):
        if len({(r["case_id"], r["text"], r["spk"], r["scenario"]) for r in (c, a, b)}) != 1:
            raise ValueError("对照和混音的目标不一致")
        print(f"  {b['case_id']:02d} {b['scenario']} {b['position']} {b['text']} "
              f"对照 {c['heard']}，混音 {a['heard']} → {b['heard']} {'命中' if b['hit'] else '漏句'}")
        if a["hit"] and not b["hit"]:
            check(f"保留第 {a['case_id']} 条原有插话", False)
    check("顺序对照至少 10/12", control["hits"] >= 10)
    minimum = 11 if enhanced else 7
    check(f"混音短插话至少 {minimum}/12", after["hits"] >= minimum)
    for scenario in ("抢话", "短回复", "反对意见"):
        groups = [[r for r in s["cases"] if r["scenario"] == scenario] for s in scores]
        counts = [sum(r["hit"] for r in group) for group in groups]
        print(f"  {scenario} 对照 {counts[0]}/4，混音 {counts[1]}/4 → {counts[2]}/4")
        check(f"{scenario} 四条齐备且命中达标", all(len(g) == 4 for g in groups)
              and counts[0] >= 3 and counts[2] >= (3 if enhanced else 2))
        if enhanced and scenario == "反对意见":
            check("复听后保留全部反对意见", counts[2] == 4)
    check("混音按人字错率及重复均未退化", after["cpwer"] <= before["cpwer"]
          and after["duplicate_units"] <= before["duplicate_units"])


def detected_short_overlaps(rows, spans):
    """一段检测至多对应一处标注。覆盖整条音频或只有擦边的片段不能计为检出。"""
    windows = [(s["case_id"], s["start_ms"], min(s["end_ms"], rows[i-1]["end_ms"]))
               for i, s in enumerate(rows) if "case_id" in s]
    duration = max(s["end_ms"] for s in rows) + 600
    matched = {key: [] for key, _, _ in windows}
    for span in spans:
        a, b = span["start_ms"], span["end_ms"]
        if not (type(a) is type(b) is int and 0 <= a < b <= duration):
            raise ValueError("短插话检测的重叠时间无效")
        start, end, key = max(((max(a, x), min(b, y), k) for k, x, y in windows),
                              key=lambda hit: hit[1] - hit[0])
        if (end - start) * 2 >= b - a:
            matched[key].append((start, end))
    detected = []
    for key, x, y in windows:
        covered, last = 0, x
        for start, end in sorted(matched[key]):
            covered += max(0, end - max(last, start))
            last = max(last, end)
        if covered >= 80 and covered * 2 >= y - x:
            detected.append(key)
    return detected


def overlap_review_ok(rows, payload, enabled):
    """复核不能丢失原区间。逐个检查新增或扩展的区间，避免多报后只数命中。"""
    runtime = payload["_runtime"]
    recovery = runtime.get("overlap_review", {}).get("short_recovery", {})
    count = recovery.get("overlap_edits", 0)
    if not count:
        return "unreviewed_overlaps" not in payload
    if (not enabled or type(count) is not int or not 0 < count <= recovery.get("handoffs", 0)
            or recovery.get("device") != runtime["device"] or not runtime["device"].startswith("cuda")
            or "unreviewed_overlaps" not in payload):
        return False
    old, new = payload["unreviewed_overlaps"], payload.get("overlaps", [])
    for spans in (old, new):
        if any(x["end_ms"] >= y["start_ms"] for x, y in zip(spans, spans[1:])):
            return False
    if any(not any(y["start_ms"] <= x["start_ms"] and x["end_ms"] <= y["end_ms"] for y in new) for x in old):
        return False
    changed = [s for s in new if s not in old]
    return (len(changed) == len(detected_short_overlaps(rows, changed)) == count
            and set(detected_short_overlaps(rows, old)) <= set(detected_short_overlaps(rows, new)))


def test_short(separator, report, script_dir=None, confirm_aed=False, profile="default", review_turns=False):
    print(f"[4] 带标注的短插话与顺序对照 {profile}")
    control, mixed = [read_short_fixture(flag, profile) for flag in (True, False)]
    verify_short_mix(control, mixed)
    # 两版均为纯人声。固定前处理并禁用机器上的热词与纠错词典。
    flags = ["--meeting", "--diarize-engine", "pyannote", "--num-speakers", "2",
             "--no-separate", "--hotwords", "", "--replace-file", ""]
    extra = ["--reconcile-overlap"]
    if separator:
        option = f'--asr-extra=--short-separator "{Path(separator).resolve()}"'
        if confirm_aed:
            option += " --short-confirm-aed"
        extra.append(option + (" --review-short-turns" if review_turns else ""))
    clean = run_pipeline(control[0], flags + extra, script_dir)
    payload = run_pipeline(mixed[0], flags + extra, script_dir)
    if not clean or not payload:
        check("顺序对照和混音均成功转写", False)
        return
    clean_stats = clean["_runtime"].get("overlap_review", {})
    for result in (clean, payload):
        check_turn_review(result, review_turns)
    clean_raw = score_short(control[1], clean, raw=True)
    clean_score = score_short(control[1], clean)
    print(f"  顺序对照 {clean_raw['hits']}/12 → {clean_score['hits']}/12，{clean_stats}")
    check("顺序对照无伪重叠，改动只恢复原先漏掉的句子",
          control_changes_ok(clean, clean_raw, clean_score, review_turns))
    stats = payload["_runtime"].get("overlap_review", {})
    print(f"  抢话校对 {stats}")
    rows = mixed[1]["speakers"]
    spans = payload.get("overlaps", [])
    original = payload.get("unreviewed_overlaps", spans)
    detected_before = detected_short_overlaps(rows, original)
    detected = detected_short_overlaps(rows, spans)
    print(f"  重叠检出 {len(detected_before)}/12 → {len(detected)}/12")
    check("复核后保留原区间，新增或扩展的区间各命中一个标注", overlap_review_ok(rows, payload, review_turns))
    check("至少 10 处重叠命中标注时间且有 CUDA 对齐", len(detected) >= 10 and not stats.get("fallback")
          and stats.get("device") == payload["_runtime"]["device"] and stats.get("aligned", 0) > 0)
    if separator:
        recovery = stats.get("short_recovery", {})
        check("短插话实际在 CUDA 分离复听", recovery.get("device") == payload["_runtime"]["device"]
              and 0 < recovery.get("separated", 0) <= recovery.get("candidates", 0)
              and not recovery.get("fallback"))
        check("无待核语义冲突，启用的独立复核均在 CUDA 上完成",
              not recovery.get("unresolved_ms") and not recovery.get("aed_fallback")
              and (not (recovery.get("confirmed") or recovery.get("reassigned")) or
                   (confirm_aed and recovery.get("aed_device") == payload["_runtime"]["device"])))
    before = score_short(mixed[1], payload, raw=True)
    after = score_short(mixed[1], payload)
    check_short_scores(clean_score, before, after, bool(separator))
    if review_turns:
        check("短句复核后全部重叠位置命中", detected == list(range(1, 13)))
        if profile in ("default", "library", "sports"):
            check("顺序与混音文字均完整命中", clean_score["hits"] == after["hits"] == 12)
            check("顺序与混音无跨人重复", clean_score["duplicate_units"] == after["duplicate_units"] == 0)
    if report:
        with Path(report).open("x", encoding="utf-8") as file:
            json.dump(dict(profile=profile, control_before=clean_raw, control=clean_score,
                           before=before, after=after, review=stats,
                           detected_before=detected_before, detected=detected,
                           overlaps_before=original, overlaps=spans, control_review=clean_stats, failures=fails),
                      file, ensure_ascii=False, indent=2)
        print(f"  逐句报告已写入 {report}")


def test_single_cer(cer_max, script_dir=None):
    print("[3] 单人素材：字错误率（CER）")
    media = FIXTURES / "single.wav"
    payload = run_pipeline(media, ["--no-diarize"], script_dir)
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
    ap.add_argument("--only", choices=["dialog", "overlap", "single", "short"], help="只跑某一组")
    ap.add_argument("--short-separator", metavar="WEIGHTS", help="增加短插话组，使用本地 Conv-TasNet 复听")
    from scripts.make_fixtures import SHORT_PROFILES
    ap.add_argument("--short-profile", choices=SHORT_PROFILES, default="default")
    ap.add_argument("--review-short-turns", action="store_true", help="额外复核短句边界与归属")
    ap.add_argument("--short-confirm-aed", action="store_true", help="用本地 FireRed 复核漏否定及归属冲突")
    ap.add_argument("--short-report", metavar="JSON", help="增加短插话组，逐句结果写入新文件")
    ap.add_argument("--skill-dir", type=Path, help="实测包含独立管线入口的用户级 funasr-transcribe 安装")
    args = ap.parse_args()

    script_dir = None
    if args.skill_dir:
        script_dir = args.skill_dir.resolve() / "scripts"
        files = ("av_to_transcript_and_minutes.py", "qwen_asr.py", "overlap_review.py")
        if not (args.skill_dir / "SKILL.md").is_file() or not all((script_dir / f).is_file() for f in files):
            ap.error("--skill-dir 缺少用户级技能入口或识别脚本")
    print(f"管线目录：{script_dir or ROOT}")

    if any(not math.isfinite(value) or value < 0 for value in (args.der_max, args.cer_max)):
        ap.error("DER / CER 上限必须是非负有限数")
    if args.compare_overlap and args.only not in (None, "overlap", "short"):
        ap.error("--compare-overlap 需要运行 overlap 或 short 组")
    if args.short_separator == "" or args.short_report == "":
        ap.error("短插话权重和报告路径不能为空")
    if (args.short_separator or args.short_report) and args.only not in (None, "short"):
        ap.error("短插话选项需要运行 short 组")
    if args.short_profile != "default" and args.only != "short":
        ap.error("--short-profile 需要 --only short")
    if args.review_short_turns and not args.short_confirm_aed:
        ap.error("--review-short-turns 需要 --short-confirm-aed")
    if args.short_confirm_aed and not args.short_separator:
        ap.error("--short-confirm-aed 需要 --short-separator")
    if args.short_report and (Path(args.short_report).exists() or not args.short_report.endswith(".json")):
        ap.error("--short-report 需要新的 .json 文件")
    short = bool(args.only == "short" or args.short_separator or args.short_report
                 or (args.compare_overlap and not args.only))
    try:
        ready = ensure_fixtures(auto=not args.no_generate, only=args.only, compare=args.compare_overlap,
                                short=short, profile=args.short_profile)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"FAIL：{exc}")
        return 1
    if not ready:
        if args.strict or short:
            print("FAIL：严格模式或短插话组需要完整合成素材")
            return 1
        print("SKIP：素材不可用（环境不支持或未生成），本次不判失败")
        return 0

    tasks = {"dialog": lambda: test_dialog_der(args.der_max, script_dir),
             "overlap": lambda: test_overlap(args.compare_overlap, script_dir),
             "single": lambda: test_single_cer(args.cer_max, script_dir)}
    if short:
        tasks["short"] = lambda: test_short(args.short_separator, args.short_report, script_dir,
                                             args.short_confirm_aed, args.short_profile, args.review_short_turns)
    for name, fn in tasks.items():
        if args.only and args.only != name:
            continue
        try:
            fn()
        except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError, wave.Error, EOFError) as exc:
            check(f"{name} 数据可评估", False, f"{type(exc).__name__}: {exc}")

    print()
    if fails:
        print(f"FAILED ({len(fails)}): {', '.join(fails)}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
