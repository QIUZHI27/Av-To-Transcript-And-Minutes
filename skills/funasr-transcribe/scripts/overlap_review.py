"""保守的抢话去重。原始发言、RTTM 和字幕不变，仅给可读稿提供候选文本。"""
from collections import defaultdict
import re


def exclusive_chunk(diarization, mapping, base_ms, keep_from):
    """沿用常规轨的跨块身份映射，前一块已覆盖的区间不重复投票。"""
    track = getattr(diarization, "exclusive_speaker_diarization", None)
    if track is None:
        return []
    spans = []
    for turn, _, speaker in track.itertracks(yield_label=True):
        label = mapping.get(str(speaker))
        start = max(keep_from, base_ms + round(turn.start * 1000))
        end = base_ms + round(turn.end * 1000)
        if label is not None and end > start:
            spans.append((start, end, label))
    return spans


def candidates(lines, overlaps):
    return [i for i, row in enumerate(lines)
            if row["text"] and any(a < row["end_ms"] and b > row["start_ms"] for a, b in overlaps)]


def _timed_text(row, alignment):
    """仅接收逐字吻合且单调有效的中文时间戳，禁用整段均分兜底。"""
    text = row["text"]
    positions = [i for i, c in enumerate(text) if c.isalnum()]
    plain = "".join(text[i] for i in positions)
    if not re.fullmatch(r"[\u3400-\u9fff]+", plain):
        return None
    tokens = alignment.get("tokens") or []
    times = alignment.get("ts") or []
    if list(plain) != list(tokens) or len(tokens) != len(times):
        return None
    base = row["start_ms"]
    last = 0
    for s, e in times:
        if not (last <= s < e <= row["end_ms"] - base):
            return None
        last = e
    return plain, positions, [(base + s, base + e) for s, e in times]


def aligned_pauses(row, alignment):
    """只记录逐字对齐且标点两侧确有停顿的边界。原分段、字幕和文字保持不变。"""
    timed = _timed_text(row, alignment)
    if not timed:
        return []
    _, positions, stamps = timed
    pauses = []
    for i in range(1, len(stamps)):
        end, start = stamps[i-1][1], stamps[i][0]
        between = row["text"][positions[i-1]+1:positions[i]]
        if start - end >= 500 and re.fullmatch(r"\s*[，。！？；,!?;][，。！？；,!?;\s]*", between):
            pauses.append([positions[i], end, start])
    return pauses


def _dominant(stamps, exclusive):
    # 只按有字的时段投票，静音和字间停顿不参与归属。
    votes = defaultdict(int)
    start, end = stamps[0][0], stamps[-1][1]
    for a, b, who in exclusive:
        if a < end and b > start:
            votes[who] += sum(max(0, min(b, e) - max(a, s)) for s, e in stamps)
    total = sum(e - s for s, e in stamps)
    if votes and sum(votes.values()) <= total:
        winner = max(votes, key=votes.get)
        if votes[winner] >= .8 * total:
            return winner
    return None


def _coincident(a, b):
    """逐字必须相交，最多五分之一的字允许边界偏差在 150–250 ms 之间。"""
    close = 0
    for (start, end), (other_start, other_end) in zip(a, b):
        drift = max(abs(start - other_start), abs(end - other_end))
        if min(end, other_end) <= max(start, other_start) or drift > 250:
            return False
        close += drift <= 150
    return close >= .8 * len(a)


def review(lines, overlaps, exclusive, aligned):
    """跨标点匹配连续共同发言。保留短应答、反对意见和时间证据不足的片段。"""
    from difflib import SequenceMatcher

    cuts = defaultdict(set)
    timed = {i: _timed_text(lines[i], stamp) for i, stamp in aligned.items()}
    active = []
    for i in sorted(timed, key=lambda j: lines[j]["start_ms"]):
        if not timed[i]:
            continue
        row = lines[i]
        active = [j for j in active if lines[j]["end_ms"] > row["start_ms"]]
        left, _, ai = timed[i]
        for j in active:
            if (row["spk"] == lines[j]["spk"] or row["spk"] is None
                    or lines[j]["spk"] is None):
                continue
            right, _, aj = timed[j]
            for x, y, n in SequenceMatcher(None, left, right, autojunk=False).get_matching_blocks():
                if n <= 8 or re.search("不|没|否决|反对|别|拒绝|异议|暂停", left + " " + right):
                    continue
                a, b = ai[x:x+n], aj[y:y+n]
                # 检查两路共同的声音区间。边界上的第一个字可以略早于第二条轨道开始。
                start, end = max(a[0][0], b[0][0]), min(a[-1][1], b[-1][1])
                if not any(s <= start and end <= e for s, e in overlaps):
                    continue
                if not _coincident(a, b):
                    continue
                winner = _dominant(a, exclusive)
                if winner not in (row["spk"], lines[j]["spk"]) or winner != _dominant(b, exclusive):
                    continue
                loser, offset = (j, y) if winner == row["spk"] else (i, x)
                _, positions, _ = timed[loser]
                text = lines[loser]["text"]
                lo, hi = positions[offset], positions[offset+n-1] + 1
                # 不能截断剩余句子，尤其不能把“不”留在被删内容的前面。
                if lo and text[lo-1] not in "，。！？；,!?;":
                    continue
                if hi < len(text) and text[hi] not in "，。！？；,!?;":
                    continue
                while hi < len(text) and text[hi] in "，。！？；,!?;":
                    hi += 1
                cuts[loser].add((lo, hi))
        active.append(i)

    edits = {}
    for i, spans in cuts.items():
        text = lines[i]["text"]
        merged = []
        for a, b in sorted(spans):
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        for a, b in reversed(merged):
            text = text[:a] + text[b:]
        edits[i] = text.strip()
    # 只有一段或全程被覆盖的说话人，独占轨可能完全漏掉。绝不能抹掉其全部发言。
    remaining = {r["spk"] for i, r in enumerate(lines)
                 if any(c.isalnum() for c in edits.get(i, r["text"]))}
    return {i: text for i, text in edits.items() if lines[i]["spk"] in remaining}


# torchaudio.pipelines.CONVTASNET_BASE_LIBRI2MIX，固定本地权重，识别时不下载模型。
SEPARATOR_SHA256 = "ddf97d8341f616c6d8d1a4b20dd51042760392c6543e9eaac276c9f96eba0f0e"


def separator_weights(path):
    import hashlib
    from pathlib import Path

    path = Path(path)
    if not path.is_file() or path.stat().st_size != 20049107:
        raise ValueError("需要本地 conv_tasnet_base_libri2mix.pt 权重")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SEPARATOR_SHA256:
        raise ValueError("Conv-TasNet 权重校验失败")
    return data


def short_pairs(lines, overlaps):
    """仅限两人交叠且主讲人清晰的短句，不用参考答案或固定话术筛选。"""
    pairs = []
    # 说话人分段可能保留了时间轴，但整句被另一人盖住，首次识别为空。
    for i, row in enumerate(lines):
        start, end = row["start_ms"], row["end_ms"]
        if (not 200 <= end - start <= 2500 or row.get("silent") or "review_text" in row
                or row.get("spk") is None or sum(c.isalnum() for c in row["text"]) > 8
                or (row.get("language") != "Chinese" and (row["text"] or row.get("language")))
                or not any(a < end and b > start for a, b in overlaps)):
            continue
        others = [j for j, s in enumerate(lines) if s["spk"] != row["spk"]
                  and s["start_ms"] < end and s["end_ms"] > start]
        if len(others) != 1:
            continue
        lead = lines[others[0]]
        if (lead.get("spk") is not None and lead.get("language") == "Chinese"
                and lead["start_ms"] <= start - 500 and lead["end_ms"] - lead["start_ms"] > 2500
                and any(min(b, end, lead["end_ms"]) - max(a, start) >= 80 for a, b in overlaps)):
            context = re.sub(r"[^\u3400-\u9fff，。！？]", "", lead["text"])[-80:]
            if context:
                pairs.append((i, others[0], context))
    return pairs


def _echo(old, lead, confidence, original_confidence, pinyin):
    """原短句与同时发言的长句重复。近音或部分重复要求两次复听都高度一致。"""
    if len(old) < 2:
        return False
    if old in lead:
        return True
    if confidence < .98:
        return False
    # 连续的同音字至少有一个原字相同。
    sound = pinyin(old)
    for k in range(len(lead) - len(old) + 1):
        part = lead[k:k+len(old)]
        if any(x == y for x, y in zip(old, part)) and sound == pinyin(part):
            return True
    if 0 < original_confidence < .9:
        from difflib import SequenceMatcher
        common = SequenceMatcher(None, old, lead, autojunk=False).find_longest_match().size
        return common >= 3 and common > len(old) / 2
    return False


_NEGATIVE = r"不|没|别|反对|异议|否决|拒绝|暂停|禁止|无|未|勿"
_CUES = _NEGATIVE + r"|同意|赞成|支持|可以|确认"


def short_edit(row, context, plain, prompted, pinyin, conflicts=None):
    """只修复双重验证的串音、低置信错字或有上文支持的同音字。"""
    old, lead = _words(row["text"]), _words(context)
    first, new = _words(plain["transcription"]), _words(prompted["transcription"])
    if (new == old or not re.fullmatch(r"[\u3400-\u9fff]{0,8}", old)
            or not all(re.fullmatch(r"[\u3400-\u9fff]{1,8}", t) for t in (first, new))
            or not all(.90 <= (p.get("confidence") or 0) <= 1 for p in (plain, prompted))):
        return None
    score = min(plain["confidence"], prompted["confidence"])
    original = row.get("confidence") or 0
    # 主讲人问句和一字应答可能用同一个字。只放行与原串音完全不同的高置信应答。
    if new in lead and not (len(new) == 1 and first == new and new not in old
                            and len(old) >= 2 and old in lead and score >= .98):
        return None
    protected, proposed = re.findall(_CUES, old), re.findall(_CUES, new)
    if protected and protected != proposed:
        if conflicts is not None and first == new and score >= .98:
            conflicts.append(prompted["transcription"])
        return None
    changes = [(a, b) for a, b in zip(old, new) if a != b]
    single = len(old) == len(new) >= 2 and len(changes) == 1
    if first == new:
        empty = not old and not proposed and score >= .98
        echo = not protected and _echo(old, lead, score, original, pinyin)
        uncertain = (single and protected == proposed and 0 < original < .93 and score >= original + .04)
        if empty or echo or uncertain:
            return prompted["transcription"]
    if first in (old, new) and single and len(old) >= 3 and prompted["confidence"] >= .98:
        a, b = changes[0]
        if b in lead and a not in lead and protected == proposed and pinyin(a) == pinyin(b):
            return prompted["transcription"]
    return None


def needs_confirmation(old, alternative):
    """只允许额外核对肯定语中的漏否定。原有的否定与反对意见绝不反向覆盖。"""
    if re.search(_NEGATIVE, old):
        return False
    return any(word in old and "不" + word in alternative for word in ("可以", "同意", "赞成", "支持", "确认"))


def _words(text):
    return re.sub(r"[，。！？、,.!?\s]", "", text)


def _transfer_candidate(short, lead, plain, prompted):
    """短句落在另一人名下的疑点，必须是一处完整分句，不能拆掉否定词。"""
    phrase = _words(plain["transcription"])
    old = _words(short["text"])
    text = lead["text"]
    if (not re.fullmatch(r"[\u3400-\u9fff]{2,8}", phrase)
            or phrase != _words(prompted["transcription"]) or phrase in old
            or not all(.98 <= (p.get("confidence") or 0) <= 1 for p in (plain, prompted))
            or re.search(_CUES, old) or "review_text" in lead or text.count(phrase) != 1
            or lead["end_ms"] - lead["start_ms"] > 10000
            or not lead["start_ms"] + 200 <= short["start_ms"] < short["end_ms"] <= lead["end_ms"] - 200):
        return None
    match = re.search(r"(?<=[，。！？；,!?;])" + phrase + r"[，。！？；,!?;]", text)
    if not match:
        return None
    remainder = text[:match.start()] + text[match.end():]
    # 首轮短句须含有主讲人的连续文字，不能覆盖清晰的独立应答。
    if any(old[k:k+3] in remainder for k in range(len(old) - 2)):
        return prompted["transcription"], remainder
    return None


def _verified_pair(results, expected, field):
    return (len(results) == 2 and all(.95 <= (r.get("confidence") or 0) <= 1
            and _words(r.get(field, "")) == _words(text) for r, text in zip(results, expected)))


def resolve_conflicts(lines, alternatives, edits, stats, confirm=None, transfers=None):
    """独立引擎核对原始发言或再次分离的两路。没有独立证据就只标记复核位置。"""
    for i, text in alternatives.items():
        transfer = (transfers or {}).get(i)
        if confirm is not None and (transfer or needs_confirmation(lines[i]["text"], text)):
            try:
                if transfer:
                    j, remainder, clips = transfer
                    votes = confirm(i, clips)
                    if j not in edits and _verified_pair(votes, (text, remainder), "text"):
                        edits[i], edits[j] = text, remainder
                        stats["reassigned"] = stats.get("reassigned", 0) + 1
                        continue
                else:
                    result = confirm(i)
                    if (result and .95 <= (result.get("confidence") or 0) <= 1
                            and result.get("text") == _words(text)):
                        edits[i] = text
                        stats["confirmed"] = stats.get("confirmed", 0) + 1
                        continue
            except (ImportError, RuntimeError, OSError, ValueError, TypeError, KeyError,
                    MemoryError, AttributeError, StopIteration, AssertionError) as exc:
                stats["aed_fallback"] = type(exc).__name__
        lines[i]["review_conflict"] = text
        stats.setdefault("unresolved_ms", []).append(lines[i]["start_ms"])
    stats["modified"] = len(edits)


def _separated_clip(audio, row, model, device, margin=800, lead=None):
    """按内外能量比选取只在插话期间活跃的一路，无法区分时放弃。"""
    import torch
    from torchaudio.functional import resample

    start, end = row["start_ms"], row["end_ms"]
    left = lead["start_ms"] if lead else max(0, start - margin)
    right = min(len(audio) // 16, lead["end_ms"] if lead else end + margin)
    if start - left < 200 or right - end < 100:
        return None
    buf = torch.as_tensor(audio[left*16:right*16], dtype=torch.float32, device=device)
    mixture = resample(buf, 16000, 8000)
    tracks = model(mixture[None, None])[0]
    if not tracks.is_cuda or not tracks.isfinite().all():
        raise RuntimeError("短插话分离没有返回有效 CUDA 音轨")
    a, b = (start - left) * 8, (end - left) * 8
    # Conv-TasNet 的输出增益不固定。先按与原信号的投影标定能量，不能把微弱残差放大成语音。
    gain = (tracks * mixture).sum(1) / tracks.square().sum(1).clamp_min(1e-12)
    inside = tracks[:, a:b].square().mean(1)
    outside = torch.cat((tracks[:, :a-800], tracks[:, b+800:]), 1).square().mean(1)
    contrast = inside / (outside + 1e-12)
    best = int(contrast.argmax())
    energy = inside * gain.square()
    if (contrast[best] < 10 or contrast[best] < 10 * contrast[1-best]
            or energy.min() < 1e-7 or energy.min() * 32 < energy.max()):
        return None
    clip = resample(tracks[best, a-800:b+800], 8000, 16000)
    clip = clip * (.8 / clip.abs().max())
    if lead:
        other = resample(tracks[1-best], 8000, 16000)
        return clip, other * (.8 / other.abs().max())
    return clip


def recover_short(lines, overlaps, audio, weights, device, infer, stats):
    """在 CUDA 上分离人声。用不同的静音边界及上下文交叉核对，整轮成功才采用。"""
    import io
    import torch
    import torchaudio
    from pypinyin import lazy_pinyin

    pairs = short_pairs(lines, overlaps)
    stats.update(candidates=len(pairs), separated=0, modified=0)
    if not pairs:
        return {}, {}, {}
    model = torchaudio.models.conv_tasnet_base(num_sources=2)
    model.load_state_dict(torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True))
    model.to(device).eval()
    stats["device"] = str(next(model.parameters()).device)
    if not stats["device"].startswith("cuda"):
        raise RuntimeError("短插话分离需要 CUDA")
    edits, alternatives, transfers = {}, {}, {}
    with torch.inference_mode():
        for offset in range(0, len(pairs), 4):
            selected, batch = [], []
            for i, lead_idx, context in pairs[offset:offset+4]:
                clip = _separated_clip(audio, lines[i], model, device)
                # 极短片段的前后可能混入下一话轮。首个窗口未区分出音轨时重试较窄窗口。
                if clip is None and lines[i]["end_ms"] - lines[i]["start_ms"] < 800:
                    clip = _separated_clip(audio, lines[i], model, device, margin=600)
                if clip is not None:
                    selected.append((i, lead_idx, context))
                    # 半秒内的短音节先保留原边界，防止静音长过有效发声。
                    plain_pad = 0 if lines[i]["end_ms"] - lines[i]["start_ms"] < 500 else 120
                    for pad_ms, prompt in ((plain_pad, ""), (240, context)):
                        margin = 16 * pad_ms
                        padded = torch.nn.functional.pad(clip, (margin, margin))
                        batch.append((padded.cpu().numpy(), prompt))
            if not batch:
                continue
            results = infer(batch)
            if len(results) != len(batch):
                raise ValueError("短插话复听返回数量不符")
            stats["separated"] += len(selected)
            for j, (i, lead_idx, context) in enumerate(selected):
                conflicts = []
                text = short_edit(lines[i], context, results[2*j], results[2*j+1], lazy_pinyin, conflicts)
                if text:
                    edits[i] = text
                elif conflicts:
                    alternatives[i] = conflicts[0]
                else:
                    lead = lines[lead_idx]
                    expected = _transfer_candidate(lines[i], lead, results[2*j], results[2*j+1])
                    if not expected:
                        continue
                    alternatives[i] = expected[0]
                    # 用完整主讲段再分一次。两路无提示复听须恰好得到插话和去掉该句的全文。
                    pair = _separated_clip(audio, lines[i], model, device, lead=lead)
                    if pair is not None:
                        clips = [torch.nn.functional.pad(part, (1920, 1920)).cpu().numpy() for part in pair]
                        votes = infer([(clip, "") for clip in clips])
                        if _verified_pair(votes, expected, "transcription"):
                            transfers[i] = lead_idx, expected[1], clips
    return edits, alternatives, transfers
