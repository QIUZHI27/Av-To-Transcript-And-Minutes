#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""转写/说话人分离基准评测：DER（说话人分离错误率）与 CER（字错误率）。

为什么需要这个：管线里每一项优化（切分策略、说话人数、声纹库、对齐后端）的效果，
在合成 TTS 素材上测不出来。没有真实标注基线，改动只能靠"感觉变好了"。

标注格式（JSON，一个素材一份，放在素材同目录 <素材名>.ref.json）：
  {
    "speakers": [                      # 可选：真实说话人分段
      {"start_ms": 0,     "end_ms": 5200,  "spk": "张三"},
      {"start_ms": 5200,  "end_ms": 9000,  "spk": "李四"}
    ],
    "text": "完整正确文本（用于 CER，可省略）"
  }
  要算 cpWER 时给每段加 text：
      {"start_ms": 0, "end_ms": 5200, "spk": "张三", "text": "这一段他说的原话"}
  只有时间轴没有逐段文本时不报 cpWER——按时长把全文摊到各人头上，会把标注本身的
  位置误差算成模型错误，那个数字比没有更糟。

三个指标各管一件事，必须一起看：
  DER（0.25s 容差）  谁在什么时候说，边界微抖不计错——通行口径，可与论文对齐
  DER（无容差）      同一份预测的边界精度；与上面那个的差值变大 = 边界被弄粗了
  cpWER             把每个人的话拼成一串再比字，同时惩罚"归属错"与"识别错"，
                    比 DER 更贴近"这份稿子能不能直接用"

用法：
  # 评测单份素材（会自动跑管线出转写结果，再比对）
  python benchmark_quality.py 会议录音.m4a

  # 只比对已有产物（不重跑转写）
  python benchmark_quality.py 会议录音.m4a --hyp 输出目录/会议录音/会议原文-会议录音.json

  # 批量：目录下每个 <名>.ref.json 对应一个 <名> 素材
  python benchmark_quality.py ./素材目录 --report 基线.json

  # 与历史基线对比，看这次改动是变好还是变坏
  python benchmark_quality.py ./素材目录 --report 新.json --compare 基线.json

DER 依赖 pyannote.metrics（已随 pyannote.audio 装上）；缺失时跳过 DER 只算 CER。
CER 自写：中文按字、英文按词，编辑距离/参考长度。不引入 jiwer 这类重依赖。
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import unicodedata
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


# ---------------- 编辑距离与 CER ----------------

def _norm_units(text, lang_hint=None):
    """把文本切成可比较单元：中文按字，英文按词，数字与标点规整。

    转写文本里的标点、空白、全半角差异不该计入错误率，先统一剔除；
    英文词按空白切，中文逐字——混排文本两种都做，按字符类别分流。
    """
    if not text:
        return []
    t = unicodedata.normalize("NFKC", text)   # 全角转半角
    units = []
    buf = []
    for ch in t:
        if ch.isalnum():
            if "\u4e00" <= ch <= "\u9fff":     # CJK 统一表意文字
                if buf:
                    units.append("".join(buf).lower())
                    buf = []
                units.append(ch)
            else:
                buf.append(ch)
        else:
            if buf:
                units.append("".join(buf).lower())
                buf = []
    if buf:
        units.append("".join(buf).lower())
    return units


def edit_distance(a, b):
    """Levenshtein 距离（滚动数组，O(len(a)*len(b)) 空间 O(min)）"""
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1,          # 删除
                           cur[j - 1] + 1,        # 插入
                           prev[j - 1] + (ca != cb)))  # 替换
        prev = cur
    return prev[-1]


def cer(ref_text, hyp_text):
    """字错误率 = 编辑距离 / 参考长度。参考为空时返回 None（无从比较）"""
    ref = _norm_units(ref_text)
    hyp = _norm_units(hyp_text)
    if not ref:
        return None
    return edit_distance(ref, hyp) / len(ref)


# ---------------- DER ----------------

def der_from_segments(ref_segments, hyp_segments, collar=0.25):
    """用 pyannote.metrics 算 DER。返回 (der, detail dict) 或 (None, {"reason": ...})

    collar 默认 0.25 秒（论文通行口径）：段边界抖动不计错误。传 0 得到"无容差"
    版本——两个数字一起看才有信息量：容差内一致、无容差变差，说明边界精度在退化，
    而 0.25 秒容差会把这类退化吃掉。只报一个数容易把"更准"和"更粗"看成一回事。
    """
    try:
        from pyannote.core import Annotation, Segment
        from pyannote.metrics.diarization import DiarizationErrorRate
    except Exception as e:
        return None, {"reason": f"pyannote.metrics 不可用: {type(e).__name__}"}

    def build(segs):
        ann = Annotation(uri="x")
        for s in segs:
            label = s.get("spk") if s.get("spk") is not None else s.get("spk_name")
            if label is None or not str(label).strip():
                raise ValueError("缺少说话人标签")
            start, end = float(s["start_ms"]) / 1000, float(s["end_ms"]) / 1000
            if not 0 <= start < end < math.inf:
                raise ValueError("时间区间无效")
            ann[Segment(start, end), str(label)] = str(label)
        return ann

    try:
        ref, hyp = build(ref_segments), build(hyp_segments)
    except (KeyError, TypeError, ValueError) as exc:
        return None, {"reason": f"无法计算 DER：{exc}"}
    if not ref:
        return None, {"reason": "参考为空"}
    # collar 是构造参数而非调用参数（pyannote.metrics 4.x）：0.25s 容差让段边界的
    # 微抖动不计错误，这是 DER 评测的通行做法；传错位置会 TypeError。
    metric = DiarizationErrorRate(collar=collar)
    value = metric(ref, hyp)
    comp = metric[:]
    if comp["total"] <= 0:
        return None, {"reason": "扣除边界容差后没有可评分的参考时长"}
    return float(value), {
        "miss_s": round(float(comp["missed detection"]), 2),
        "false_alarm_s": round(float(comp.get("false alarm", 0.0)), 2),
        "confusion_s": round(float(comp.get("confusion", 0.0)), 2),
        "total_s": round(float(comp.get("total", 0.0)), 2),
    }


def cpwer(ref_segs, hyp_segs, assignment=None):
    """按说话人匹配。两边都补空串，漏掉的发言算删除，多出的发言算插入。"""
    if not ref_segs or any(s.get("spk") is None or not (s.get("text") or "").strip()
                           for s in ref_segs):
        return None
    from scipy.optimize import linear_sum_assignment

    def speakers(segments):
        groups = {}
        for seg in sorted(segments, key=lambda s: s.get("start_ms", 0)):
            groups.setdefault(seg.get("spk"), []).extend(_norm_units(seg.get("text")))
        return groups

    ref_groups, hyp_groups = speakers(ref_segs), speakers(hyp_segs or [])
    ref, hyp = list(ref_groups.values()), list(hyp_groups.values())
    total = sum(map(len, ref))
    if not total:
        return None
    n = max(len(ref), len(hyp))
    ref.extend([[]] * (n - len(ref)))
    hyp.extend([[]] * (n - len(hyp)))
    distances = [[edit_distance(r, h) for h in hyp] for r in ref]
    rows, cols = linear_sum_assignment(distances)
    if assignment is not None:
        labels, predicted = list(ref_groups), list(hyp_groups)
        assignment.update({labels[i]: predicted[j] for i, j in zip(rows, cols)
                           if i < len(labels) and j < len(predicted)})
    return sum(distances[i][j] for i, j in zip(rows, cols)) / total


def short_targets(ref):
    """短插话必须与另一人实际相交，时长不超过 2.5 秒，至多 8 个识别单元。"""
    return [s for s in ref if 0 < s["end_ms"] - s["start_ms"] <= 2500
            and 0 < len(_norm_units(s.get("text"))) <= 8
            and any(t["spk"] != s["spk"] and t["start_ms"] < s["end_ms"]
                    and s["start_ms"] < t["end_ms"] for t in ref)]


def anchor_mapping(ref, hyp):
    """有单人引导段时按时间确定身份，不让待评分的答案反过来决定谁在说话。"""
    mapping = {}
    for row in (s for s in ref if s.get("anchor")):
        start, end = row["start_ms"], row["end_ms"]
        votes, covered = {}, {}
        for line in sorted(hyp, key=lambda s: s["start_ms"]):
            who = line.get("spk")
            a = max(start, line["start_ms"], covered.get(who, start))
            b = min(end, line["end_ms"])
            if b > a and who is not None:
                votes[who] = votes.get(who, 0) + b - a
                covered[who] = b
        winners = [who for who, ms in votes.items() if ms > (end - start) / 2]
        if len(winners) != 1 or mapping.get(row["spk"], winners[0]) != winners[0]:
            return {}
        mapping[row["spk"]] = winners[0]
    return mapping if len(set(mapping.values())) == len(mapping) else {}


def timed_phrases(hyp):
    """只有逐字对齐返回了标点和至少半秒的停顿，才允许拆开同一人的长发言。"""
    for line in hyp:
        text = line.get("text") or ""
        start, pos = line["start_ms"], 0
        for cut, last, following in line.get("overlap_pauses", []):
            if (not all(type(v) is int for v in (cut, last, following))
                    or not pos < cut < len(text) or not text[cut].isalnum()
                    or not text[pos:cut].rstrip().endswith(tuple("，。！？；,!?;"))
                    or not start < last <= following - 500 < following < line["end_ms"]):
                raise ValueError("无效的插话分句边界")
            yield dict(spk=line["spk"], start_ms=start, end_ms=last, text=text[pos:cut])
            pos, start = cut, following
        yield dict(spk=line["spk"], start_ms=start, end_ms=line["end_ms"], text=text[pos:])


def short_matches(targets, hyp, mapping):
    """完整短句、同人、时间相交，预测中的同一次发言最多记一分。

    只拼接同人、各自接触目标且间隔不超过 200 ms 的碎片，避免把拆开的
    “我不。/ 同意。”漏算，或把其中的“同意”算作肯定。单靠标点不能断句。
    """
    from collections import defaultdict

    by_speaker = defaultdict(list)
    for i, line in enumerate(sorted(timed_phrases(hyp), key=lambda s: s["start_ms"])):
        units = _norm_units(line.get("text"))
        if units:
            by_speaker[line["spk"]].append((i, line["start_ms"], line["end_ms"], units))

    hits, used = [False] * len(targets), set()
    for i, row in sorted(enumerate(targets), key=lambda pair: pair[1]["end_ms"]):
        if row["spk"] not in mapping:
            continue
        groups = []
        for part in by_speaker[mapping[row["spk"]]]:
            _, start, end, _ = part
            if start >= row["end_ms"]:
                break
            if end <= row["start_ms"]:
                continue
            if not groups or not 0 <= start - groups[-1][-1][2] <= 200:
                groups.append([])
            groups[-1].append(part)
        wanted = _norm_units(row["text"])
        for group in sorted(groups, key=lambda g: g[-1][2]):
            ids = {p[0] for p in group}
            if not ids.intersection(used) and [u for p in group for u in p[3]] == wanted:
                used.update(ids)
                hits[i] = True
                break
    return hits


def overlap_metrics(ref, hyp):
    """统计重叠发言里重复的连续文本和短插话的同人召回。无短句标注时不报满分。"""
    from difflib import SequenceMatcher

    mapping = {}
    score = cpwer(ref, hyp, mapping)
    # 只有文字、没有时间轴的预测仍可算 cpWER，但不能把重复数误报为零。
    if any(s.get("spk") is None or not all(type(s.get(k)) in (int, float) for k in ("start_ms", "end_ms"))
           or not 0 <= s["start_ms"] < s["end_ms"] < math.inf for s in [*ref, *hyp]):
        return {"cpwer": score, "duplicate_units": None, "short_count": None, "short_recall": None}
    if any(s.get("anchor") for s in ref):
        mapping = anchor_mapping(ref, hyp)
    short = short_targets(ref)
    recovered = sum(short_matches(short, hyp, mapping)) if short else 0
    duplicate = 0
    active = []
    for row in sorted(hyp, key=lambda s: s["start_ms"]):
        active = [other for other in active if other["end_ms"] > row["start_ms"]]
        for other in active:
            if row["spk"] != other["spk"]:
                matches = SequenceMatcher(None, _norm_units(row.get("text")), _norm_units(other.get("text")),
                                          autojunk=False).get_matching_blocks()
                duplicate += sum(block.size for block in matches if block.size >= 4)
        active.append(row)
    return {"cpwer": score, "duplicate_units": duplicate, "short_count": len(short),
            "short_recall": recovered / len(short) if short and score is not None else None}


# ---------------- 取预测结果 ----------------

def reference_media(ref):
    """同时支持 clip.wav.ref.json 和 clip.ref.json，裸名多义时拒绝猜测。"""
    from av_to_transcript_and_minutes import MEDIA_EXTS
    stem = ref.name[:-len(".ref.json")]
    exact = ref.with_name(stem)
    if exact.suffix.lower() in MEDIA_EXTS and exact.is_file():
        return exact
    candidates = [p for p in ref.parent.iterdir() if p.stem == stem and p.is_file()
                  and p.suffix.lower() in MEDIA_EXTS]
    return candidates[0] if len(candidates) == 1 else None


def engine_args(extra_args):
    """未明确选引擎时固定本地 Qwen，避免继承全局云端配置。"""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--asr-engine", default="qwen", choices=("qwen", "aed", "auto", "cloud"))
    args, rest = parser.parse_known_args(extra_args)
    return args.asr_engine, rest


def check_prediction(payload, engine):
    """同时核对用户所选引擎与实际加载的模型，auto 只允许本地路由。"""
    models = {"aed": ("FireRedASR2-AED",), "qwen": ("Qwen3-ASR-",),
              "cloud": ("qwen-audio-", "qwen3.8-omni-"), "auto": ("Qwen3-ASR-", "FireRedASR2-AED")}
    runtime = payload.get("_runtime") or {}
    if (payload.get("_engine") != engine or not (payload.get("engine") or "").startswith(models[engine])
            or runtime.get("asr") != "inference"
            or (engine != "cloud" and not re.fullmatch(r"cuda(?::[0-9]+)?", runtime.get("device", "")))):
        raise ValueError("实际识别模型、设备或推理状态与评测设置不符")


def run_pipeline(media, extra_args, meeting=True, script_dir=None):
    """独占工作目录，直接消费本次命令的逐段响应，禁止回捞旧结果。"""
    engine, extra = engine_args(extra_args)
    entry = (script_dir or SCRIPT_DIR) / "av_to_transcript_and_minutes.py"
    cmd = [sys.executable, str(entry), str(media.resolve())]
    if meeting:
        cmd.append("--meeting")
    env = dict(os.environ, PYTHONUTF8="1", AV2M_REQUIRE_GPU="1")
    env.pop("VOICE_ASR_SCRIPT", None)
    with tempfile.TemporaryDirectory(prefix="av2m-eval-") as tmp:
        cmd += [*extra, "--asr-engine", engine, "--require-gpu", "--force",
                "--json", "--include-transcript", "-o", tmp]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env=env, timeout=7200)
    if r.returncode:
        raise ValueError(f"管线退出 {r.returncode}，{r.stderr[-500:]}")
    response = json.loads(r.stdout)
    item, = response["items"]
    runtime = item["runtime"]
    if (response.get("success") is not True or response.get("exit_code") != 0 or item.get("status") != "done"
            or Path(item["source"]).resolve() != media.resolve() or response["options"]["engine"] != engine
            or not response.get("transcript") or not re.fullmatch(
                r"cuda(?::[0-9]+)?", (response.get("gpu_check") or {}).get("device", ""))):
        raise ValueError("本轮素材、引擎、GPU 或逐段结果不匹配")
    payload = dict(response["transcript"], _runtime=runtime, _engine=engine)
    check_prediction(payload, engine)
    return payload


def prediction_key(media, extra_args):
    from tools.run_state import file_hash, digest
    engine, params = engine_args(extra_args)
    dictionaries = [SCRIPT_DIR / d for d in ("hotwords.txt", "replace_dict.txt")]
    for i, arg in enumerate(params):
        if arg.partition("=")[0] in ("--replace-file", "--speaker-db"):
            path = arg.partition("=")[2] or (params[i+1] if i+1 < len(params) else "")
            if path:
                dictionaries.append(Path(path))
    return {"sha256": file_hash(media), "engine": engine,
            "settings": digest([params, [file_hash(p) if p.is_file() else None for p in dictionaries]])}


def prediction_path(media, key):
    from tools.run_state import digest
    return media.parent / "separated_out" / "benchmark" / (digest([media.name, key]) + ".json")


def evaluate_one(media: Path, ref_path: Path, hyp_path=None, run=True, extra_args=()):
    from tools.run_state import digest, write_json
    name = media.name if media else ref_path.name
    result = {"media": name}
    try:
        ref = json.loads(ref_path.read_text(encoding="utf-8-sig"))
        if not isinstance(ref, dict) or not (ref.get("speakers") or ref.get("text")):
            raise ValueError("标注缺少正文和说话人")
        result["reference_sha256"] = digest(ref)
        key = prediction_key(media, extra_args) if media and media.is_file() else None
        if "audio_sha256" in ref and (not key or ref["audio_sha256"] != key["sha256"]):
            raise ValueError("音频与标注指纹不一致")
        if hyp_path is None:
            if not key:
                raise ValueError("无配对素材，或同名素材不唯一")
            hyp_path = prediction_path(media, key)
            if run:
                payload = run_pipeline(media, extra_args)
                if prediction_key(media, extra_args) != key:
                    raise ValueError("评测过程中输入或词表发生变化")
                payload["_benchmark"] = key
                payload["_checksum"] = digest(payload)
                hyp_path.parent.mkdir(parents=True, exist_ok=True)
                write_json(hyp_path, payload)
            else:
                if not hyp_path.is_file():
                    raise ValueError("无匹配的基准快照。旧版结果请用 --hyp 明确指定")
                payload = json.loads(hyp_path.read_text(encoding="utf-8"))
                if payload.get("_benchmark") != key:
                    raise ValueError("快照与当前素材或参数不匹配")
        else:
            payload = json.loads(Path(hyp_path).read_text(encoding="utf-8-sig"))
            if payload.get("_benchmark") and key and payload["_benchmark"] != key:
                raise ValueError("指定的基准快照与素材或参数不匹配")
            if extra_args and not payload.get("_benchmark"):
                raise ValueError("旧预测未记录参数，不能与 --asr-extra 联用")
        if not isinstance(payload, dict) or not any(k in payload for k in ("lines", "segments", "text")):
            raise ValueError("预测文件没有转写字段")
        if key and payload.get("_benchmark") == key:
            check_prediction(payload, key["engine"])
            if payload.get("_checksum") != digest({k:v for k,v in payload.items() if k != "_checksum"}):
                raise ValueError("预测快照校验失败，请重新执行基准")
        result.update(hyp=str(hyp_path), verified=bool(key and payload.get("_benchmark") == key),
                      model=payload.get("engine"),
                      engine=payload.get("_engine") or payload.get("engine"), sha256=(key or {}).get("sha256"),
                      settings=(key or {}).get("settings"), device=(payload.get("_runtime") or {}).get("device"))
        hyp_segs = [dict(s, spk=s.get("spk") if s.get("spk") is not None else s.get("spk_name"))
                    for s in payload.get("lines") or []]
        hyp_text = "".join(l.get("text") or "" for l in hyp_segs or payload.get("segments") or [])
        hyp_text = hyp_text or payload.get("text") or ""
        ref_text, ref_segs = ref.get("text"), ref.get("speakers") or []
        missing = result["missing"] = {}
        if ref_text and _norm_units(ref_text):
            result["ref_units"] = len(_norm_units(ref_text))
            result["edits"] = edit_distance(_norm_units(ref_text), _norm_units(hyp_text))
            result["cer"] = round(result["edits"] / result["ref_units"], 4)
        else:
            missing["cer"] = "无参考全文"
        if ref_segs:
            for field, collar in (("der", 0.25), ("der_nocollar", 0)):
                d, detail = der_from_segments(ref_segs, hyp_segs, collar)
                if field == "der":
                    result["der_detail"] = detail
                if d is None:
                    missing[field] = detail["reason"]
                elif not math.isfinite(d) or d < 0:
                    raise ValueError(f"{field} 不是有效分数")
                else:
                    result[field] = round(d, 4)
            overlap = overlap_metrics(ref_segs, hyp_segs)
            c = overlap.pop("cpwer")
            result.update(overlap)
            if overlap["duplicate_units"] is None:
                missing["duplicate_units"] = "缺少有效时间轴或说话人"
            if overlap["short_recall"] is None:
                missing["short_recall"] = "缺少可核对的短插话标注"
            if c is not None:
                result["cpwer"] = round(c, 4)
            else:
                missing["cpwer"] = "缺少逐段参考文本或说话人"
            result["ref_speakers"] = len({str(s.get("spk")) for s in ref_segs})
            result["hyp_speakers"] = len({str(s["spk"]) for s in hyp_segs if s["spk"] is not None})
        else:
            missing.update(dict.fromkeys(("der", "der_nocollar", "cpwer", "duplicate_units",
                                          "short_recall"), "无分人标注"))
        if not any(k in result for k in ("der", "cer", "cpwer")):
            result["error"] = "没有可比指标"
    except (ValueError, OSError, KeyError, TypeError, AttributeError, subprocess.TimeoutExpired) as exc:
        result["error"] = str(exc)
    return result


def aggregate(results):
    """CER 按参考单位总数加权，分人指标保留逐文件均值。"""
    valid = [r for r in results if not r.get("error")]
    out = {"count": len(results), "failed": len(results)-len(valid)}
    for key in ("cer", "der", "der_nocollar", "cpwer", "duplicate_units", "short_recall"):
        data = [r for r in valid if r.get(key) is not None]
        out[key + "_count"] = len(data)
        if data:
            values = [r[key] for r in data]
            mean = sum(values) / len(values)
            if key == "cer" and all(r.get("ref_units") for r in data):
                mean = sum(r["edits"] for r in data) / sum(r["ref_units"] for r in data)
            out[key + "_mean"] = round(mean, 4)
            out[key + "_min"] = min(values)
            out[key + "_max"] = max(values)
    return out


def valid_strict_report(report):
    """逐项核对旧报告，防止正常的汇总均值遮住无效样本。"""
    results, summary = report.get("results"), report.get("summary")
    if not results or not isinstance(summary, dict):
        return False
    metrics = ("cer", "der", "der_nocollar", "cpwer", "duplicate_units", "short_recall")
    for row in results:
        if (row.get("error") or row.get("verified") is not True
                or not row.get("sha256") or not row.get("reference_sha256")
                or not any(row.get(k) is not None for k in ("cer", "der", "cpwer"))
                or ("der_detail" in row and (row.get("der") is None or row.get("der_nocollar") is None))):
            return False
        for key in metrics:
            value = row.get(key)
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)
                                      or value < 0 or (key == "short_recall" and value > 1)):
                return False
        count = row.get("short_count")
        if ((count is not None and (type(count) is not int or count < 0))
                or bool(count) != (row.get("short_recall") is not None)):
            return False
    try:
        actual = aggregate(results)
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return False
    return all(summary.get(k + "_mean") == actual.get(k + "_mean") for k in metrics) and all(
        summary[key] == actual[key] for key in actual if key in summary and key.endswith("count"))


def compare(old, new):
    """两份报告对比：只报变化量与方向，不替用户判断好坏阈值"""
    def samples(report, metric):
        return sorted((r["sha256"], r["reference_sha256"]) for r in report["results"]
                      if not r.get("error") and r.get(metric) is not None)

    comparable = all(rep.get("results") and all(r.get("sha256") and r.get("reference_sha256")
                     for r in rep["results"] if not r.get("error")) for rep in (old, new))
    rows = []
    for key, label, better in (("cer_mean", "CER", "lower"), ("der_mean", "DER", "lower"),
                               ("der_nocollar_mean", "DER(无容差)", "lower"), ("cpwer_mean", "cpWER", "lower"),
                               ("duplicate_units_mean", "重复单元", "lower"), ("short_recall_mean", "短插话召回率", "higher")):
        a, b = (old.get("summary") or {}).get(key), (new.get("summary") or {}).get(key)
        if a is None or b is None:
            continue
        if not all(type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in (a, b)):
            raise ValueError(f"{label} 均值无效，不能比较")
        metric = key.removesuffix("_mean")
        if comparable and samples(old, metric) != samples(new, metric):
            raise ValueError(f"{label} 的素材或标注集合不同，不能比较均值")
        delta = b - a
        if abs(delta) < 1e-4:
            verdict = "持平"
        else:
            improved = (delta < 0) if better == "lower" else (delta > 0)
            verdict = "改善" if improved else "变差"
        rows.append({"metric": label, "before": a, "after": b,
                     "delta": round(delta, 4), "verdict": verdict})
    return rows


def selftest():
    """自检：CER 边界 + DER 一致性（同输入应得 0）"""
    fails = []
    def check(name, cond, detail=""):
        print(f"  {'PASS' if cond else 'FAIL'} {name} {detail if not cond else ''}")
        if not cond:
            fails.append(name)

    print("[1] CER")
    check("完全相同为 0", cer("今天天气很好", "今天天气很好") == 0.0)
    check("标点不计入", cer("今天天气很好。", "今天天气很好") == 0.0)
    check("全半角归一", cer("ＡＢＣ", "ABC") == 0.0)
    check("错一字 = 1/6", abs(cer("今天天气很好", "今天天汽很好") - 1 / 6) < 1e-9,
          cer("今天天气很好", "今天天汽很好"))
    check("多字计入", cer("今天", "今天天气") == 1.0)
    check("参考为空返回 None", cer("", "任意") is None)
    check("英文按词比较", abs(cer("hello world", "hello word") - 0.5) < 1e-9)

    print("[2] 编辑距离")
    check("空对空", edit_distance([], []) == 0)
    check("空对非空", edit_distance([], ["a", "b"]) == 2)
    check("对称性", edit_distance(list("abc"), list("abd")) == edit_distance(list("abd"), list("abc")))

    print("[3] DER（需 pyannote.metrics）")
    segs = [{"start_ms": 0, "end_ms": 3000, "spk": "A"},
            {"start_ms": 3000, "end_ms": 6000, "spk": "B"}]
    try:
        from pyannote.metrics.diarization import DiarizationErrorRate  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name not in {"pyannote", "pyannote.core", "pyannote.metrics"}:
            raise
        der_checked = False
        print("  SKIP DER（未安装 pyannote.metrics）")
    else:
        der_checked = True
        d, detail = der_from_segments(segs, segs)
        check("完全相同 DER=0", d is not None and abs(d) < 1e-6, detail)
        wrong = [{"start_ms": 0, "end_ms": 3000, "spk": "B"},
                 {"start_ms": 3000, "end_ms": 6000, "spk": "B"}]
        d2, _ = der_from_segments(segs, wrong)
        check("错标一人 DER=0.5", d2 is not None and abs(d2 - 0.5) < 1e-6, d2)
        for changes in ({"spk": None}, {"start_ms": 4000}, {"end_ms": math.inf}):
            invalid = [dict(segs[0], **changes), segs[1]]
            check(f"拒绝无效说话人或时间 {changes}", der_from_segments(segs, invalid)[0] is None)
        tiny = [dict(segs[0], end_ms=100)]
        check("扣除容差后无参考时长不能判为满分", der_from_segments(tiny, tiny)[0] is None)
        d0, _ = der_from_segments(segs, segs, collar=0.0)
        check("无容差同输入仍为 0", d0 is not None and abs(d0) < 1e-6, d0)
        # 边界抖动 0.1 秒：容差内（0.25s）不计错误，无容差版必须能看见
        shift = [{"start_ms": 100, "end_ms": 3000, "spk": "A"},
                 {"start_ms": 3000, "end_ms": 6000, "spk": "B"}]
        dc, _ = der_from_segments(segs, shift)
        dn, _ = der_from_segments(segs, shift, collar=0.0)
        check("容差内抖动不计错误", dc is not None and abs(dc) < 1e-6, dc)
        check("无容差能看见边界抖动", dn is not None and dn > 0, dn)

    print("[4] cpWER（说话人归属 + 文字错误一起算）")
    ref_txt = [{"start_ms": 0, "end_ms": 3000, "spk": "A", "text": "今天天气很好"},
               {"start_ms": 3000, "end_ms": 6000, "spk": "B", "text": "明天可能下雨"}]
    check("完全一致为 0",
          cpwer(ref_txt, [dict(s) for s in ref_txt]) == 0.0,
          cpwer(ref_txt, ref_txt))
    # 两人标签互换：拼串后按最优置换仍能对上，cpWER 应仍为 0（这正是它与 DER 的分工）
    swapped = [{"start_ms": 0, "end_ms": 3000, "spk": "X", "text": "今天天气很好"},
               {"start_ms": 3000, "end_ms": 6000, "spk": "Y", "text": "明天可能下雨"}]
    check("标签可置换（不惩罚纯改名）", cpwer(ref_txt, swapped) == 0.0, cpwer(ref_txt, swapped))
    # 两人内容被并到一个标签下：拼串后无法靠置换救回，必须被惩罚
    merged = [{"start_ms": 0, "end_ms": 3000, "spk": "X", "text": "今天天气很好"},
              {"start_ms": 3000, "end_ms": 6000, "spk": "X", "text": "明天可能下雨"}]
    v = cpwer(ref_txt, merged)
    check("两人内容并成一人被惩罚", v is not None and v > 0.4, v)
    check("缺逐段文本返回 None",
          cpwer([{"start_ms": 0, "end_ms": 3000, "spk": "A"}], swapped) is None)

    print()
    if fails:
        print(f"FAILED ({len(fails)}): {', '.join(fails)}")
        return 1
    print("SELFTEST PASS" if der_checked else "已执行项通过，SKIP DER")
    return 0


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="转写/分离质量基准：DER（分离错误率）+ CER（字错误率）")
    ap.add_argument("target", nargs="?", help="素材文件、素材目录，或单份 .ref.json")
    ap.add_argument("--hyp", help="明确指定单份预测 JSON。默认重新执行本地 CUDA 管线")
    ap.add_argument("--strict", action="store_true", help="有失败样本、未验证预测或无法计算的已标注指标则非零退出")
    ap.add_argument("--report", help="把评测报告写到该 JSON")
    ap.add_argument("--compare", help="与旧报告对比，输出变化量")
    ap.add_argument("--no-run", action="store_true", help="不跑管线，只比对已有产物")
    ap.add_argument("--selftest", action="store_true", help="跑自检（不需要素材）")
    ap.add_argument("--asr-extra", default=None, help="透传给管线的额外参数")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if not args.target:
        ap.error("需要指定素材文件、目录或 .ref.json（或使用 --selftest）")

    target = Path(args.target)
    from av_to_transcript_and_minutes import split_asr_extra
    extra_args = split_asr_extra(args.asr_extra or "")
    if target.is_dir():
        pairs = [(reference_media(ref), ref) for ref in sorted(target.rglob("*.ref.json"))]
        if not pairs:
            ap.error(f"{target} 下没有 *.ref.json 标注文件")
    elif target.is_file() and target.name.endswith(".ref.json"):
        pairs = [(reference_media(target), target)]
    else:
        ref = target.with_name(target.name + ".ref.json")
        if not ref.is_file():
            ref = target.with_suffix(".ref.json")
        if not ref.is_file():
            ap.error(f"找不到标注文件 {ref.name}")
        pairs = [(target, ref)]
    if args.hyp and len(pairs) != 1:
        ap.error("--hyp 只允许比对单份标注")

    results = []
    for media, ref in pairs:
        print(f"\n=== 评测 {media.name if media else ref.name} ===")
        r = evaluate_one(media, ref, args.hyp, run=not args.no_run, extra_args=extra_args)
        results.append(r)
        if r.get("error"):
            print(f"  失败: {r['error']}")
        else:
            parts = []
            if r.get("cer") is not None:
                parts.append(f"CER {r['cer']:.2%}")
            if r.get("der") is not None:
                parts.append(f"DER {r['der']:.2%}")
                if r.get("der_nocollar") is not None:
                    parts.append(f"DER(无容差) {r['der_nocollar']:.2%}")
                parts.append(f"说话人 参考{r.get('ref_speakers')}/预测{r.get('hyp_speakers')}")
            if r.get("cpwer") is not None:
                parts.append(f"cpWER {r['cpwer']:.2%}")
            if not r["verified"]:
                parts.append("手工指定预测，来源未验证")
            print("  " + "  ".join(parts) if parts else "  无可比指标（标注缺 speakers 或 text）")

    summary = aggregate(results)
    report = {"summary": summary, "results": results}

    print("\n=== 汇总 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if any(r.get("der_detail") for r in results):
        for r in results:
            if r.get("der_detail") and "miss_s" in r["der_detail"]:
                d = r["der_detail"]
                print(f"  {r['media']}: miss {d['miss_s']}s / 误报 {d['false_alarm_s']}s / "
                      f"混淆 {d['confusion_s']}s / 总时长 {d['total_s']}s")

    if args.compare and args.report and Path(args.compare).resolve() == Path(args.report).resolve():
        ap.error("不能覆盖参与比较的旧报告")
    out_path = args.report
    if out_path:
        Path(out_path).write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
        print(f"\n报告已写入 {out_path}")

    if args.strict and not valid_strict_report(report):
        print("严格模式未通过，请检查失败样本、预测来源和指标依赖", file=sys.stderr)
        return 1
    if args.compare:
        old = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        print(f"\n=== 与 {args.compare} 对比 ===")
        if args.strict and not valid_strict_report(old):
            print("旧报告的样本、指标或汇总未通过严格检查", file=sys.stderr)
            return 1
        if any(r.get("verified") is not True or not r.get("sha256") or not r.get("reference_sha256")
               or r.get("error") for rep in (old, report) for r in (rep.get("results") or [{}])):
            print("对比含失败样本或未核验的旧数据，不能确认样本一致", file=sys.stderr)
        try:
            rows = compare(old, report)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        if not rows:
            print("  两份报告没有可对比的指标")
            if args.strict:
                return 1
        for row in rows:
            fmt = ".2f" if row["metric"] == "重复单元" else ".2%"
            print(f"  {row['metric']}: {row['before']:{fmt}} → {row['after']:{fmt}} "
                  f"({row['delta']:+{fmt}}) {row['verdict']}")
    return int(summary["failed"] == summary["count"])


if __name__ == "__main__":
    sys.exit(main())
