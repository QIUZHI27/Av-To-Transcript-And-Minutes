"""保守的抢话与短句复核。保留原始发言、RTTM 和字幕，候选文字和归属仅应用于可读稿。"""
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


def _transfer_candidate(short, lead, plain, prompted, *, duplicate=False):
    """短句落在长句中，必须是一处完整分句。重复与错位分别核对。"""
    phrase = _words(plain["transcription"])
    old = _words(short["text"])
    text = lead["text"]
    if (not re.fullmatch(r"[\u3400-\u9fff]{2,8}", phrase)
            or phrase != _words(prompted["transcription"])
            or not all(.98 <= (p.get("confidence") or 0) <= 1 for p in (plain, prompted))
            or "review_text" in lead or text.count(phrase) != 1
            or lead["end_ms"] - lead["start_ms"] > 10000
            or not lead["start_ms"] + 200 <= short["start_ms"] < short["end_ms"] <= lead["end_ms"] - 200):
        return None
    match = re.search(r"(?<=[，。！？；,!?;])" + phrase + r"[，。！？；,!?;]", text)
    if not match:
        return None
    remainder = text[:match.start()] + text[match.end():]
    if duplicate:
        if (phrase == old and len(phrase) >= 4 and .98 <= (short.get("confidence") or 0) <= 1
                and min(len(_words(text[:match.start()])), len(_words(text[match.end():]))) >= 4):
            return short["text"], remainder
        return None
    if phrase in old or re.search(_CUES, old):
        return None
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


def _separate(audio, left, right, model, device):
    """两路分离共用同一输入和尺度估计，保留未缩放音轨供复听。"""
    import torch
    from torchaudio.functional import resample

    buf = torch.as_tensor(audio[left*16:right*16], dtype=torch.float32, device=device)
    mixture = resample(buf, 16000, 8000)
    tracks = model(mixture[None, None])[0]
    if not tracks.is_cuda or tracks.shape != (2, len(mixture)) or not tracks.isfinite().all():
        raise RuntimeError("短插话分离没有返回有效 CUDA 音轨")
    # Conv-TasNet 的输出增益不固定。按与原信号的投影标定能量，避免把微弱残差放大成语音。
    gain = (tracks * mixture).sum(1) / tracks.square().sum(1).clamp_min(1e-12)
    return tracks, gain


def _residual(audio, left, right, main, device):
    """从 16 kHz 原音减去主讲声，保留分离器降采样丢失的高频辅音。"""
    import torch
    from torchaudio.functional import resample

    original = torch.as_tensor(audio[left*16:right*16], device=device)
    return original - resample(main, 8000, 16000)


def _separated_clip(audio, row, model, device, margin=800, lead=None, residual=False):
    """按内外能量比选取只在插话期间活跃的一路，无法区分时放弃。"""
    import torch
    from torchaudio.functional import resample

    start, end = row["start_ms"], row["end_ms"]
    left = lead["start_ms"] if lead else max(0, start - margin)
    right = min(len(audio) // 16, lead["end_ms"] if lead else end + margin)
    if start - left < 200 or right - end < 100:
        return None
    tracks, gain = _separate(audio, left, right, model, device)
    a, b = (start - left) * 8, (end - left) * 8
    inside = tracks[:, a:b].square().mean(1)
    outside = torch.cat((tracks[:, :a-800], tracks[:, b+800:]), 1).square().mean(1)
    contrast = inside / (outside + 1e-12)
    best = int(contrast.argmax())
    energy = inside * gain.square()
    if (contrast[best] < 10 or contrast[best] < 10 * contrast[1-best]
            or energy.min() < 1e-7 or energy.min() * 32 < energy.max()):
        return None
    if residual:
        main = tracks[1-best] * gain[1-best]
        clip = _residual(audio, left, right, main, device)[2*(a-800):2*(b+800)]
    else:
        clip = resample(tracks[best, a-800:b+800], 8000, 16000)
    clip = clip * (.8 / clip.abs().max().clamp_min(1e-6))
    if lead:
        other = resample(tracks[1-best], 8000, 16000)
        return clip, other * (.8 / other.abs().max())
    return clip


def _aed_votes(confirm, i, clips):
    """FireRed 原生结果用 text，统一到复听使用的 transcription。不得把缺失投票视为否决。"""
    rows = confirm(i, clips)
    if (not rows or len(rows) != len(clips) or any(not isinstance(r.get("text"), str) for r in rows)):
        raise ValueError("FireRed 复听结果不完整")
    return [dict(r, transcription=r["text"]) for r in rows]


def _spoken_during_reply(vote, start_ms, end_ms):
    """主讲人的其余文字必须在插话位置仍有发音，不能仅凭两人说了同一句就删。"""
    stamps = vote.get("timestamp") or []
    previous, tokens, inside = 0, [], 0
    for token, a, b in stamps:
        if not previous <= a < b or b == float("inf"):
            return False
        tokens.append(token)
        previous = b
        if start_ms <= (a + b) * 500 <= end_ms:
            inside += 1
    return inside >= 2 and "".join(tokens) == vote.get("text")


def _confirm_duplicate(i, row, lead, other, clips, expected, confirm):
    # 从主讲人整段分离出两路，同时核对两路全文、插话期间的字级时间和有声帧。
    start = row["start_ms"] - lead["start_ms"]
    end = row["end_ms"] - lead["start_ms"]
    frames = other[start*16:end*16].unfold(0, 160, 160)
    active = frames.square().mean(1) > .0225 * other.square().mean()
    if active.float().mean() < .5:
        return False
    votes = _aed_votes(confirm, i, clips)
    return (_verified_pair(votes, expected, "transcription")
            and _spoken_during_reply(votes[1], start+120, end+120))


def _onset_candidate(row, lead, plain, prompted, pinyin):
    """重叠发生在词首。首音后只容许第二字同音，否定、表决或数字均保留。"""
    old = _words(row["text"])
    new = _words(prompted["transcription"])
    confidence = row.get("confidence") or 0
    overlap = lead["end_ms"] - row["start_ms"]
    return (80 <= overlap <= (row["end_ms"] - row["start_ms"]) / 2
            and re.fullmatch(r"[\u3400-\u9fff]{3,8}", old)
            and re.fullmatch(r"[\u3400-\u9fff]{3,8}", new)
            and new[0] != old[0] and new[2:] == old[2:] and pinyin(new[1]) == pinyin(old[1])
            and new not in _words(lead["text"])
            and not re.search(_CUES + r"|[零〇一二两三四五六七八九十百千万亿]", old + new)
            and 0 < confidence < 1 and _words(plain["transcription"]) == new
            and all(max(.98, confidence+.04) <= (r.get("confidence") or 0) <= 1
                    for r in (plain, prompted)))


def _empty_candidate(row, context, plain, prompted):
    """空转写的极短语音，补静音后可能多出尾字。存在语义冲突时禁止补写。"""
    word = _words(plain["transcription"])
    other = _words(prompted["transcription"])
    return (not row["text"] and row["end_ms"] - row["start_ms"] < 500
            and .95 <= (plain.get("confidence") or 0) <= 1
            and re.fullmatch(r"[\u3400-\u9fff]", word) and word not in context
            and (other == word or (other == word + "的" and 0 < (prompted.get("confidence") or 0) < .90))
            and not re.search(_CUES, word))


def _verify_empty(audio, row, model, device, plain, infer):
    """扩大分离窗口，只去掉额外的低能量尾垫。双窗口复听必须一致。"""
    batch = []
    # 不把同时发言的长句作为提示，避免单字结果被上文带偏。
    for margin in (1200, 1600):
        clip = _separated_clip(audio, row, model, device, margin=margin)
        if clip is None or clip[-1600:].square().mean() > .0025 * clip[:-1600].square().mean():
            return False
        batch.append((clip[:-1600].cpu().numpy(), ""))
    votes = infer(batch)
    return len(votes) == 2 and all(
        .98 <= (r.get("confidence") or 0) <= 1
        and _words(r["transcription"]) == _words(plain["transcription"]) for r in votes)


def _interior_candidates(lines, overlaps):
    """双人会话中，查找长句内部被分成极短空段或完全丢失的应答。"""
    speakers = {r["spk"] for r in lines}
    if len(speakers) != 2 or None in speakers or not overlaps:
        return
    established = {r["spk"] for r in lines if r.get("language") == "Chinese"
                   and not r.get("silent") and r["end_ms"]-r["start_ms"] >= 2000
                   and len(_words(r["text"])) >= 6}
    if established != speakers:
        return
    for group in _isolated_groups(lines):
        if len(group) > 2:
            continue
        i = group[0]
        lead = lines[i]
        a, b = lead["start_ms"], lead["end_ms"]
        if (not 2700 <= b-a <= 9000 or lead.get("language") != "Chinese" or lead.get("silent")
                or not .95 <= (lead.get("confidence") or 0) <= 1
                or not re.fullmatch(r"[\u3400-\u9fff]{8,40}", _words(lead["text"]))
                or {"raw_text", "review_text", "review_conflict"} & lead.keys()):
            continue
        nearby = [(x, y) for x, y in overlaps if x < b and a < y]
        if len(group) == 1:
            if not nearby:
                other, = speakers - {lead["spk"]}
                yield i, None, other
            continue
        j = group[1]
        reply = lines[j]
        start, end = reply["start_ms"], reply["end_ms"]
        if (lead["spk"] == reply["spk"] or reply.get("silent") or not 60 <= end-start <= 250
                or start-a < 600 or b-end < 200 or not nearby
                or any(x < start-60 or y > end+60 for x, y in nearby)
                or {"raw_text", "review_text", "review_conflict"} & reply.keys()):
            continue
        if not reply["text"] or (re.fullmatch(r"[A-Za-z]{1,3}[.!?]?", reply["text"])
                                 and 0 < (reply.get("confidence") or 0) < .8):
            yield i, j, reply["spk"]


def _interior_burst(tracks):
    """在标定后的 8 kHz 双轨上确认独立的单个短发声。时间单位为 10 ms。"""
    import torch
    if (tracks.ndim != 2 or tracks.shape[0] != 2 or tracks.shape[1] < 60*80
            or not torch.isfinite(tracks).all()):
        return None
    levels = tracks.unfold(1, 80, 80).square().mean(-1).sqrt()
    idx = int(levels.square().mean(-1).argmin())
    side, main = levels[idx], levels[1-idx]
    peak = int(side.argmax())
    active = (side > side[peak] * .055).nonzero().flatten()
    active = active[(active-peak).abs() < 43]
    if active.numel() < 16:
        return None
    a, b = int(active[0]), int(active[-1])+1
    if a < 20 or b+20 > len(side) or not 20 <= b-a <= 60:
        return None
    # 插话前后必须仍由主讲人说话；排除弱残响、主次轨交换及不同时发声的接话。
    outside = torch.cat([side[:a-5], side[b+5:]])
    power = side[a:b].square().mean()
    lead = main[a:b].square().mean()
    shared = (side[a:b] > side[peak]*.04) & (main[a:b] > main.max()*.04)
    if (power < 1e-6 or not 1/16 <= power/lead.clamp_min(1e-12) <= 16
            or power < 100*outside.square().mean() or outside.max() > .25*side[peak]
            or min(main[max(0,a-40):a].square().mean(), main[b:b+40].square().mean()) < power/16
            or int(shared.sum()) < max(12, (b-a)/2)):
        return None
    # 分离器有时在某个音节把同一人复制到两轨，反相信号也算串音。
    pair = tracks[:, a*80:b*80]
    if torch.nn.functional.cosine_similarity(pair[0], pair[1], dim=0).abs() > .75:
        return None
    return idx, a, b


def _one_char(text):
    word = _words(text)
    return (re.fullmatch(r"[\u3400-\u9fff]", word)
            and not re.search(_CUES + r"|[零〇一二两三四五六七八九十百千万亿]", word))


def _interior_vote(context, votes, aed):
    if len(votes) != 2 or len(aed) != 2:
        return None
    word = _words(votes[0]["transcription"])
    if (not _one_char(word) or word in context or not all(
            _words(v["transcription"]) == word and .97 <= (v.get("confidence") or 0) <= 1
            for v in votes)):
        return None
    # 短音节沿用单音独立复核的门槛，两种边界都要得到同一个字。
    if not all(_words(v["transcription"]) == word and .30 <= (v.get("confidence") or 0) <= 1
               for v in aed):
        return None
    return word + "。"


def _interior_reply(lead, fragment, audio, model, device, infer, confirm, i):
    a, b = lead["start_ms"], lead["end_ms"]
    if fragment:
        mid = (fragment["start_ms"]+fragment["end_ms"])//2
        windows = [(mid-1200, mid+800), (mid-900, mid+600)]
    else:
        # 缺失整段时，给分离器保留长句两侧的自然停顿，避免截掉主声首尾。
        windows = [(a-150, b+150), (a-500, b+500)]
    clips, spans = [], []
    for (left, right), pad in zip(windows, (100, 60)):
        if left < 0 or right*16 > len(audio):
            return None
        tracks, gain = _separate(audio, left, right, model, device)
        scaled = tracks*gain[:, None]
        burst = _interior_burst(scaled)
        if burst is None:
            return None
        idx, x, y = burst
        start, end = left+x*10, left+y*10
        if start < a+200 or end > b-200:
            return None
        spans.append((start, end))
        x, y = x*10-pad, y*10+pad
        residual = _residual(audio, left, right, scaled[1-idx], device)[x*16:y*16]
        clips.append((residual * (.8/residual.abs().max().clamp_min(1e-6))).cpu().numpy())
    start, end = max(x for x, _ in spans), min(y for _, y in spans)
    if (end-start < .65*max(y-x for x, y in spans)
            or fragment and not start <= mid <= end):
        return None
    votes = infer([(clip, "") for clip in clips])
    if len(votes) != 2 or not _one_char(votes[0]["transcription"]):
        return None
    word = _interior_vote(lead["text"], votes, _aed_votes(confirm, i, clips))
    if word:
        return start, end, word


def _echo_onset(first, context, votes, aed, finals):
    """仅在短句整段串音后复核首辅音。保留数字、表态、声调和其余各字。"""
    old = _words(first)
    if len(votes) != 2 or len(aed) != 2:
        return first
    new = _words(votes[0]["transcription"])
    if (not re.fullmatch(r"[\u3400-\u9fff]{3,8}", new) or new in _words(context)
            or new == old or new[1:] != old[1:]
            or re.search(_CUES + r"|[零〇一二两三四五六七八九十百千万亿]", old + new)
            or not _verified_pair(votes, (new, new), "transcription")
            or not _verified_pair(aed, (new, new), "transcription")):
        return first
    sounds = finals(old[0]+new[0])
    if len(sounds) == 2 and sounds[0] == sounds[1] and re.fullmatch(r"[a-z]+[1-4]", sounds[0]):
        return new + first[len(old):]
    return first


def _review_echo(i, row, lead, text, context, audio, model, device, neutral, confirm):
    """对明确来自主讲的串音，以不同上下文分离复听，避免丢失词首。"""
    from pypinyin import Style, lazy_pinyin

    original = _words(row["text"])
    if (len(original) < 2 or original not in _words(context) or row["end_ms"] > lead["end_ms"]
            or not re.fullmatch(r"[\u3400-\u9fff]{3,8}", _words(text)) or re.search(_CUES, text)):
        return text
    probes = []
    for margin in (800, 1200):
        clip = _separated_clip(audio, row, model, device, margin=margin, residual=True)
        if clip is None:
            return text
        probes.append(clip.cpu().numpy())
    votes = neutral([(p, "") for p in probes])
    if len(votes) != 2 or _words(votes[0]["transcription"]) == _words(text):
        return text
    return _echo_onset(text, context, votes, _aed_votes(confirm, i, probes),
                       lambda s: lazy_pinyin(s, style=Style.FINALS_TONE3))


def recover_short(lines, overlaps, audio, weights, device, infer, stats, confirm=None, neutral=None):
    """在 CUDA 上分离人声。用不同的静音边界及上下文交叉核对，整轮成功才采用。"""
    import io
    import torch
    import torchaudio
    from pypinyin import lazy_pinyin

    pairs = short_pairs(lines, overlaps)
    centers = _handoffs(lines, overlaps) if confirm is not None else []
    interior = list(_interior_candidates(lines, overlaps)) if confirm and neutral else []
    recovered = []
    stats.update(candidates=len(pairs), separated=0, modified=0)
    if confirm is not None:
        stats.update(handoffs=len(centers)+len(interior), interior_candidates=len(interior), overlap_edits=0)
    if not pairs and not centers and not interior:
        return {}, {}, {}, [], []
    model = torchaudio.models.conv_tasnet_base(num_sources=2)
    model.load_state_dict(torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True))
    model.to(device).eval()
    stats["device"] = str(next(model.parameters()).device)
    if not stats["device"].startswith("cuda"):
        raise RuntimeError("短插话分离需要 CUDA")
    edits, alternatives, transfers = {}, {}, {}
    with torch.inference_mode():
        additions = _review_handoffs(centers, overlaps, audio, model, device)
        for i, j, speaker in interior:
            reply = _interior_reply(lines[i], None if j is None else lines[j], audio, model,
                                    device, neutral, confirm, i)
            if reply:
                start, end, text = reply
                additions.append((start, end))
                if j is None:
                    recovered.append(dict(start_ms=start, end_ms=end, spk=speaker, text=text))
                else:
                    edits[j] = text
                stats["interior_edits"] = stats.get("interior_edits", 0) + 1
        # 200–250 ms 的空段也可能出现在普通候选中，不能覆盖已独立确认的字。
        pairs = [candidate for candidate in pairs if candidate[0] not in edits]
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
                    if confirm and neutral:
                        corrected = _review_echo(i, lines[i], lines[lead_idx], text, context,
                                                 audio, model, device, neutral, confirm)
                        if text != corrected:
                            stats["onsets"] = stats.get("onsets", 0) + 1
                            text = corrected
                    edits[i] = text
                elif conflicts:
                    alternatives[i] = conflicts[0]
                elif confirm and _onset_candidate(lines[i], lines[lead_idx], results[2*j],
                                                  results[2*j+1], lazy_pinyin):
                    expected = results[2*j]["transcription"]
                    votes = _aed_votes(confirm, i, [batch[2*j][0], batch[2*j+1][0]])
                    if _verified_pair(votes, (expected, expected), "transcription"):
                        edits[i] = expected
                        stats["onsets"] = stats.get("onsets", 0) + 1
                elif confirm and _empty_candidate(lines[i], context, results[2*j], results[2*j+1]):
                    if _verify_empty(audio, lines[i], model, device, results[2*j], infer):
                        edits[i] = results[2*j]["transcription"]
                        stats["empty"] = stats.get("empty", 0) + 1
                else:
                    lead = lines[lead_idx]
                    duplicate = bool(confirm and _words(lines[i]["text"]) == _words(results[2*j]["transcription"])
                                     and any(a <= lines[i]["start_ms"] and lines[i]["end_ms"] <= b
                                             for a, b in overlaps))
                    expected = _transfer_candidate(lines[i], lead, results[2*j], results[2*j+1],
                                                   duplicate=duplicate)
                    if not expected:
                        continue
                    if not duplicate:
                        alternatives[i] = expected[0]
                    # 用完整主讲段再分一次。两路无提示复听须恰好得到插话和去掉该句的全文。
                    pair = _separated_clip(audio, lines[i], model, device, lead=lead)
                    if pair is not None:
                        clips = [torch.nn.functional.pad(part, (1920, 1920)).cpu().numpy() for part in pair]
                        votes = infer([(clip, "") for clip in clips])
                        if not _verified_pair(votes, expected, "transcription"):
                            continue
                        if not duplicate:
                            transfers[i] = lead_idx, expected[1], clips
                        elif (lead_idx not in edits and _confirm_duplicate(
                                i, lines[i], lead, pair[1], clips, expected, confirm)):
                            edits[lead_idx] = expected[1]
                            stats["duplicates"] = stats.get("duplicates", 0) + 1
    if additions:
        stats["overlap_edits"] = len(additions)
    return edits, alternatives, transfers, additions, recovered


def _isolated_groups(lines):
    """只看两侧留空的完整发言。交叠、邻近他人发言和已校对的片段不参与。"""
    group, right = [], -1
    for i in sorted(range(len(lines)), key=lambda k: lines[k]["start_ms"]):
        start = lines[i]["start_ms"]
        if group and start - right >= 400:
            yield group
            group = []
        group.append(i)
        right = max(right, lines[i]["end_ms"])
    if group:
        yield group


def _span(lines, indexes):
    return lines[indexes[0]]["start_ms"], lines[indexes[-1]]["end_ms"]


def _handoffs(lines, overlaps):
    """仅复核两侧留空、长句与另一人短答紧接或轻微交叠的交接点。"""
    centers = []
    for group in _isolated_groups(lines):
        if not 2 <= len(group) <= 5:
            continue
        rows = [lines[i] for i in group]
        voiced = [s for s in rows if _words(s["text"])]
        if len(voiced) != 2 or voiced[0] is not rows[0]:
            continue
        lead, reply = voiced
        a, b = lead["start_ms"], reply["end_ms"]
        end, start = lead["end_ms"], rows[1]["start_ms"]
        speakers = {lead["spk"], reply["spk"]}
        # 分人偶尔在交接点来回切出几个空碎片。只容许其出现在交接附近，不跨过第三人。
        if (len(speakers) != 2 or None in speakers or end-a <= 2500 or not 400 <= b-reply["start_ms"] <= 2500
                or not 0 <= end-start <= 200 or reply["start_ms"]-start > 200
                or any(s.get("language") != "Chinese" for s in voiced)
                or any(s["spk"] not in speakers or s.get("silent") or s["end_ms"] <= s["start_ms"]
                       for s in rows)
                or any(s is not reply and s["end_ms"] > start+200 for s in rows[1:])):
            continue
        nearby = [(x, y) for x, y in overlaps if x < b and y > a]
        if not nearby:
            centers.append((start+end)//2)
        elif len(nearby) == 1:
            x, y = nearby[0]
            if start <= x < y <= start+200:
                centers.append((x+y)//2)
    return centers


def _joint_activity(tracks, fine=False):
    """10 ms 步长。两路须交换主次并排除串音，返回交接前后 300 ms 的活动掩码。"""
    valid_widths = (1210*8,) if fine else (1040*8, 1240*8)
    if (tracks.ndim != 2 or tracks.shape[0] != 2 or tracks.shape[1] not in valid_widths
            or not tracks.is_cuda or not tracks.isfinite().all()):
        raise ValueError("交接复核需要两条完整的 CUDA 音轨")
    width = 10 if fine else 40
    frames = tracks.unfold(1, width*8, 10*8)
    energy = frames.square().mean(2)
    # 各窗口最外侧 300 ms 作为独讲参考，主声轨须强至少 20 dB。
    left, right = energy[:, :30].mean(1), energy[:, -30:].mean(1)
    if (left.argmax() == right.argmax() or any(
            p.max() < 1e-7 or p.max() < 100*p.min() for p in (left, right))):
        return None
    corr = (frames[0]*frames[1]).mean(1).abs() / (energy[0]*energy[1]).clamp_min(1e-20).sqrt()
    # 短帧定位音节边缘，不能单独触发补检。主发声部分始终用 40 ms 帧核对。
    ratio, limit = (.001, .75) if fine else (.01, .5)
    active = ((energy.amin(0) >= 1e-7) & (energy.amin(0) >= ratio*energy.amax(0))
              & (energy >= ratio*energy.amax(1, keepdim=True)).all(0) & (corr < limit))
    mid = len(active)//2
    return active[mid-30:mid+31].tolist()


def _joint_run(masks):
    """只取两种窗口都逐帧支持且穿过交接点的连续段，遇空即止。"""
    if len(masks) != 2 or any(mask is None or len(mask) != 61 for mask in masks):
        return None
    joint = [a and b for a, b in zip(*masks)]
    mid = lo = hi = len(joint)//2
    if not joint[mid]:
        return None
    while lo > 0 and joint[lo-1]:
        lo -= 1
    while hi+1 < len(joint) and joint[hi+1]:
        hi += 1
    if lo == 0 or hi == len(joint)-1:
        return None  # 缺少一侧的终止证据
    start, end = (lo-mid)*10-5, (hi-mid)*10+5
    if start <= -40 and end >= 40 and end-start >= 120:
        return start, end
    return None


def _edge_run(coarse, fine):
    """交接点偏移时，须由两种窗口、两种帧长共同确认，两条音节边界各自对齐。"""
    if any(len(pair) != 2 or any(m is None or len(m) != 61 for m in pair) for pair in (coarse, fine)):
        return None
    if not all(m[30] for m in coarse + fine):
        return None
    edges = [[i for i, active in enumerate(mask) if active] for mask in fine]
    if any(points[0] == 0 or points[-1] == 60 for points in edges):
        return None
    if any(abs(edges[0][k]-edges[1][k]) > 3 for k in (0, -1)):
        return None
    joint = [i for i, (a, b) in enumerate(zip(*fine)) if a and b]
    lo, hi = joint[0], joint[-1]
    # 短帧双路同时活跃至少八成，断裂不超过一个长帧。长帧独立支持至少 120 ms 且过半。
    strong = [i for i in range(lo, hi+1) if coarse[0][i] and coarse[1][i]]
    if (len(joint)*5 < (hi-lo+1)*4 or any(b-a > 4 for a, b in zip(joint, joint[1:]))
            or len(strong) < 12 or 2*len(strong) <= hi-lo+1):
        return None
    # 两种帧长、两次分离在首尾都同时听见两人，才采纳该边界。
    supported = [i for i in strong if fine[0][i] and fine[1][i]]
    if supported[0] <= 26 and supported[-1] >= 34:
        return (supported[0]-30)*10-5, (supported[-1]-30)*10+5
    return None


def _review_handoffs(centers, overlaps, audio, model, device):
    additions = []
    for center in centers:
        if center < 1200 or center+800 > len(audio)//16:
            continue
        windows = []
        for pre in (800, 1200):
            tracks, gain = _separate(audio, center-pre, center+800, model, device)
            windows.append(tracks[:, (pre-620)*8:(pre+620)*8] * gain[:, None])
        # 两组独讲参考区相差 100 ms，分别检查连续段和音节边缘。两种证据都必须跨过交接点。
        core = _joint_run([_joint_activity(w[:, 100*8:-100*8]) for w in windows])
        edges = _edge_run([_joint_activity(w) for w in windows],
                          [_joint_activity(w[:, 15*8:-15*8], fine=True) for w in windows])
        spans = [s for s in (core, edges) if s]
        if spans:
            a = center + min(s[0] for s in spans)
            b = center + max(s[1] for s in spans)
            if not any(x <= a and y >= b for x, y in overlaps):
                additions.append((a, b))
    return additions


def isolated_candidates(lines, overlaps):
    """按原始时间轴筛选误拆词、错分短句与独立的长句声纹样本。"""
    words, turns, anchors = [], [], defaultdict(list)
    speakers = {s["spk"] for s in lines}
    previous_anchor = None
    for group in _isolated_groups(lines):
        lead, previous_anchor = previous_anchor, None
        if len(group) > 5:
            continue
        rows = [lines[i] for i in group]
        a, b = _span(lines, group)
        if (any(s.get("silent") or "review_text" in s or "raw_text" in s or "review_conflict" in s
                or s["spk"] is None or s["end_ms"] <= s["start_ms"] for s in rows)
                or any(not 0 <= y["start_ms"] - x["end_ms"] <= 40 for x, y in zip(rows, rows[1:]))
                or any(x < b and y > a for x, y in overlaps)):
            continue
        voiced = [i for i in group if lines[i]["text"].strip()]
        if not voiced or any(lines[i].get("language") != "Chinese" for i in voiced):
            continue
        text = "".join(_words(lines[i]["text"]) for i in voiced)
        if len(group) == 1:
            row = rows[0]
            if 2800 <= b-a <= 10000 and len(text) > 8:
                anchors[row["spk"]].append((a, b))
                if "review_spk" not in row and .95 <= (row.get("confidence") or 0) <= 1:
                    previous_anchor = row
            elif (lead is not None and len(speakers) == 2 and row["spk"] == lead["spk"]
                  and 400 <= a-lead["end_ms"] <= 1500 and 750 <= b-a <= 2500
                  and "review_spk" not in row and .95 <= (row.get("confidence") or 0) <= 1
                  and re.fullmatch(r"[\u3400-\u9fff]{2,8}[。！？]?", row["text"])):
                # 短答可能整段沿用了上一长句的身份。原段与去掉两端的核心段
                # 都须通过两套声纹比对；文字仍由两个引擎在原段上独立核对。
                trim = min(100, (b-a)//10)
                turns.append((voiced, (a, b), (a+trim, b-trim)))
            elif (350 <= b-a <= 700 and re.fullmatch(r"[\u3400-\u9fff]{2}", text)
                  and not re.search(_CUES, text)):
                words.append(group[0])
            continue
        # 同一句被交替贴了两种标签。只允许一个人有文字，另一人全是空片段。
        if (len(speakers) != 2 or {s["spk"] for s in rows} != speakers
                or len({lines[i]["spk"] for i in voiced}) != 1 or len(voiced) > 2
                or not 750 <= b-a <= 2500 or not re.fullmatch(r"[\u3400-\u9fff]{2,8}", text)
                or not all(.95 <= (lines[i].get("confidence") or 0) <= 1 for i in voiced)
                or any(r["end_ms"] - r["start_ms"] > 400 for r in rows if not r["text"].strip())):
            continue
        x, y = _span(lines, voiced)
        if y-x >= 550 and (a, b) != (x, y) and all(
                lines[v]["start_ms"] - lines[u]["end_ms"] <= 200 for u, v in zip(voiced, voiced[1:])):
            turns.append((voiced, (a, b), (x, y)))
    return words, turns, anchors


def _one_syllable(rms):
    """单个连续能量峰且末端有静音，取两种不同的首尾裁剪，单位为 10 ms。"""
    import math
    if not rms or not all(math.isfinite(r) and r >= 0 for r in rms) or max(rms) < .001:
        return []
    peak = max(rms)
    strong = [i for i, r in enumerate(rms) if r >= peak * .4]
    if len(strong) < 8 or any(b-a > 3 for a, b in zip(strong, strong[1:])):
        return []
    bounds = []
    for level in (.05, .1):
        active = [i for i, r in enumerate(rms) if r > peak * level]
        lo, hi = active[0], active[-1] + 1
        if not 20 <= hi-lo <= 50 or hi > len(rms)-5:
            return []
        bounds.append((lo * 160, hi * 160))
    return bounds if bounds[0] != bounds[1] else []


def _syllable_vote(old, votes, pinyin):
    """仅检查鼻音韵尾后疑似多出的同部位塞音。两种边界、两种引擎都要认成同一字。"""
    if len(votes) != 4 or not re.fullmatch(r"[\u3400-\u9fff]{2}", old):
        return False
    new = _words(votes[0].get("transcription", ""))
    if (not re.fullmatch(r"[\u3400-\u9fff]", new) or re.search(_CUES, old + new)
            or not all(_words(r.get("transcription", "")) == new and
                       minimum <= (r.get("confidence") or 0) <= 1
                       for r, minimum in zip(votes, (.98, .98, .30, .30)))):
        return False
    sounds = pinyin(old)
    return (len(sounds) == 2 and sounds[0].endswith("ng") and sounds[1].startswith(("g", "k"))
            and pinyin(new) == sounds[:1])


def speaker_agrees(matrices, n_old, n_new):
    """两套声纹均需在整句和有字区间支持换人，且逐段比对与质心一致。"""
    import numpy as np
    if len(matrices) != 2 or min(n_old, n_new) < 3:
        return False
    for vectors in matrices:
        vectors = np.asarray(vectors)
        if (vectors.ndim != 2 or len(vectors) != n_old+n_new+2 or not np.isfinite(vectors).all()
                or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=.001)):
            return False
        old, new = vectors[:n_old], vectors[n_old:-2]
        means = np.stack([old.mean(0), new.mean(0)])
        norms = np.linalg.norm(means, axis=1, keepdims=True)
        if norms.min() < .5:
            return False
        centers = means / norms
        for probe in vectors[-2:]:
            first, second = centers @ probe
            if (second < .55 or second-first < .20
                    or np.min(new @ probe) <= np.max(old @ probe)):
                return False
    return True


def _check_owners(pending, anchors, embeddings):
    """同一录音的参考声纹只提一次，按原说话人排序后逐项核对。"""
    if not pending:
        return {}
    refs, indexes = [], {}
    for who, rows in anchors.items():
        indexes[who] = list(range(len(refs), len(refs) + min(len(rows), 8)))
        refs.extend(rows[:8])
    spans = refs + [span for _, _, whole, spoken in pending for span in (whole, spoken)]
    vectors = embeddings(spans)
    if len(vectors) != 2 or any(len(matrix) != len(spans) for matrix in vectors):
        raise ValueError("复核声纹与时间片段数不一致")
    result = {}
    for j, (ids, current, _, _) in enumerate(pending):
        other, = indexes.keys() - {current}
        old, new = indexes[current], indexes[other]
        first = len(refs) + 2*j
        order = old + new + [first, first+1]
        if speaker_agrees([[m[k] for k in order] for m in vectors], len(old), len(new)):
            result[tuple(ids)] = other
    return result


def _reply_candidates(lines, overlaps, tones):
    """上句出现了读音相近的字时才考虑联听。候选字不传给识别引擎。"""
    groups = list(_isolated_groups(lines))
    pairs = []
    for left, right in zip(groups, groups[1:]):
        if len(left) != 1 or len(right) != 1:
            continue
        i, j = left[0], right[0]
        lead, reply = lines[i], lines[j]
        a, b = lead["start_ms"], reply["end_ms"]
        text, old = _words(lead["text"]), _words(reply["text"])
        if (lead["spk"] == reply["spk"] or reply["start_ms"]-lead["end_ms"] > 1500
                or not 2800 <= lead["end_ms"]-a <= 8000 or not 750 <= b-reply["start_ms"] <= 2500
                or any(s["spk"] is None or s.get("silent") or s.get("language") != "Chinese"
                       or not .95 <= (s.get("confidence") or 0) <= 1
                       or {"raw_text", "review_text", "review_spk", "review_conflict"} & s.keys()
                       for s in (lead, reply))
                or not re.fullmatch(r"[\u3400-\u9fff]{8,32}", text)
                or not re.fullmatch(r"[\u3400-\u9fff]{3,8}[。！？]?", reply["text"])
                or old[-1] in text or any(x < b and y > a for x, y in overlaps)):
            continue
        last = tones(old)[-1]
        if not re.fullmatch("[a-z]+[1-4]", last):
            continue
        sounds = tones(text)
        donors = {c for c, sound in zip(text, sounds) if re.fullmatch(last[:-1]+"[1-4]", sound)}
        if len(donors) != 1 or last in sounds:
            continue
        donor, = donors
        if not re.search(r"[零〇一二三四五六七八九十百千万亿两]", old[-1]+donor):
            pairs.append((i, j, donor))
    return pairs


def _reply_vote(lead, reply, donor, votes, aed):
    """需联听原音、带上文短答与独立 AED 全文相符，末字确实在回复区间。"""
    if len(votes) != 2 or not all(.98 <= (r.get("confidence") or 0) <= 1 for r in [*votes, aed]):
        return None
    old = _words(reply["text"])
    new = _words(votes[1]["transcription"])
    joint = _words(lead["text"]) + new
    if (new != old[:-1]+donor or new in _words(lead["text"])
            or re.findall(_CUES, old) != re.findall(_CUES, new)
            or _words(votes[0]["transcription"]) != joint or aed["text"] != joint):
        return None
    start = reply["start_ms"]-lead["start_ms"]
    end = reply["end_ms"]-lead["start_ms"]
    if not _spoken_during_reply(aed, start, end):
        return None
    token, a, b = aed["timestamp"][-1]
    if token == donor and start <= a*1000 < b*1000 <= end:
        return new + reply["text"][len(old):]
    return None


def review_replies(lines, overlaps, audio, infer, confirm, stats):
    from pypinyin import Style, lazy_pinyin

    pairs = _reply_candidates(lines, overlaps, lambda text: lazy_pinyin(text, style=Style.TONE3))
    edits = {}
    for i, j, donor in pairs:
        lead, reply = lines[i], lines[j]
        # 不拼音频、不截停顿、不提示目标字。两引擎联听的是同一原始连续区间。
        joint = audio[lead["start_ms"]*16:reply["end_ms"]*16]
        short = audio[reply["start_ms"]*16:reply["end_ms"]*16]
        votes = infer([(joint, ""), (short, lead["text"])])
        if len(votes) != 2:
            raise ValueError("短答上下文复听结果不完整")
        if _words(votes[1]["transcription"]) == _words(reply["text"]):
            continue
        aed, = _aed_votes(confirm, j, [joint])
        new = _reply_vote(lead, reply, donor, votes, aed)
        if new:
            edits[j] = new
    stats.update(reply_candidates=len(pairs), reply_edits=len(edits))
    return edits


def _ending_candidates(lines, overlaps):
    """只复听两人交接时尾音独立、其后留有停顿的短答。"""
    speakers = {s["spk"] for s in lines}
    if len(speakers) != 2 or None in speakers:
        return
    order = sorted(range(len(lines)), key=lambda k: lines[k]["start_ms"])
    prior_end = 0
    for k, i in enumerate(order[1:], 1):
        if k > 1:
            prior_end = max(prior_end, lines[order[k-2]]["end_ms"])
        lead, row = lines[order[k-1]], lines[i]
        a, b = row["start_ms"], row["end_ms"]
        if (lead["spk"] == row["spk"] or not 550 <= b-a <= 1250
                or not 2500 <= lead["end_ms"]-lead["start_ms"] <= 9000
                or not -450 <= a-lead["end_ms"] <= 1500
                or any(s.get("language") != "Chinese" or s.get("silent")
                       or not .90 <= (s.get("confidence") or 0) <= 1
                       or {"review_text", "review_spk", "review_conflict", "raw_text"} & s.keys()
                       for s in (lead, row))
                or (k+1 < len(order) and lines[order[k+1]]["start_ms"] < b+400)
                or prior_end > a
                or not re.fullmatch(r"[\u3400-\u9fff]{2,4}(?:[了也耶一]|，[\u3400-\u9fff]{1,2})[。！]?", row["text"])
                or re.search(_CUES, row["text"])):
            continue
        alone = max([a, lead["end_ms"]] + [y for x, y in overlaps if x < b and y > a])
        if b-alone >= 400:
            yield i, alone-a


def _fading_tail(signal, onset, end):
    """16 kHz 波形。末端须是连续衰减的低频拖音，有独立起声或持续亮音时保留。"""
    import torch

    if not 0 < onset < end <= len(signal) or not 1600 <= end-onset <= 4000:
        return False
    tail = signal[onset:end]
    rms = tail.unfold(0, 160, 160).square().mean(1).sqrt()
    peak = signal.unfold(0, 160, 160).square().mean(1).sqrt().max()
    if not (peak > 0 and rms.max() < .65*peak and rms.min() > .06*peak
            and rms[-3:].mean() < .60*rms[:3].mean()
            and (rms - rms.cummin(0).values).max() < .2*peak):
        return False
    frames = tail.unfold(0, 640, 160) * torch.hann_window(640, device=signal.device)
    power = torch.fft.rfft(frames).abs().square()
    low = power[:, :20].sum(1) / power.sum(1).clamp_min(1e-9)  # 40 ms 窗，500 Hz 以下
    return bool(low.min() > .8 and low.mean() > .9)


def _glide_conflict(text, other, pinyin):
    """两引擎在句尾滑音上分歧。逗号后的首音若并非前一字的韵尾，不删。"""
    prefix = other[:-1]
    if not (2 <= len(prefix) <= 4 and text.startswith(prefix) and other[-1] in "一也耶"):
        return False
    extra = text[len(prefix):]
    if not extra or _words(text) == other or pinyin(extra[-1]) not in (["yi"], ["ye"]):
        return False
    if re.search(_CUES + r"|[零〇两二三四五六七八九十百千万亿]", text+other):
        return False
    if "一" in text+other:
        # 日期、序号、金额等不能因尾音弱而删数词。只接受语气助词与孤立滑音的争议。
        if (not re.fullmatch(r"[稍暂略请先再][等候缓停]", prefix)
                or {extra, other[-1]} not in ({"一", "也"}, {"一", "耶"})):
            return False
    if extra.startswith("，") and len(extra) == 3:
        before, after = pinyin(prefix[-1]+extra[1])
        return len(after) >= 2 and before.endswith(after) and before != after
    return extra in ("一", "也", "耶")


def _glide_vote(text, other, votes, independent):
    """整句加静音后的歧义必须仍局限在词尾。两个切点的四次识别均须支持同一前缀。"""
    if len(votes) != 3 or len(independent) != 2:
        return False
    prefix = other[:-1]
    full = _words(votes[0].get("transcription", ""))
    return (bool(prefix) and bool(text) and full != _words(text) and full[:-1] == prefix
            and full[-1] in (text[-1], other[-1]) and .65 <= (votes[0].get("confidence") or 0) <= 1
            and all(_words(v.get("transcription", "")) == prefix and .95 <= (v.get("confidence") or 0) <= 1
                    for v in [*votes[1:], *independent]))


def _particle_vote(votes, independent, pinyin):
    """单次原音须有稳定的 l 声母和 a 韵腹。重复解码只作辅证，不能单独决定改字。"""
    if len(votes) != 4 or len(independent) != 4:
        return False
    first, second = independent[:2]
    syllable = first.get("transcription", "")
    if (not _one_char(syllable) or syllable != second.get("transcription")
            or pinyin(syllable) not in (["la"], ["lai"])
            or not all(.70 <= (v.get("confidence") or 0) <= 1 for v in (first, second))):
        return False
    expected = ("啦"*3, "啦"*3, "啊", "啊"*3, "啊", "啊"*3)
    minimum = (.85, .85, .95, .95, .30, .70)
    return all(_words(v.get("transcription", "")) == word and low <= (v.get("confidence") or 0) <= 1
               for v, word, low in zip([*votes, *independent[2:]], expected, minimum))


def review_endings(lines, overlaps, audio, device, infer, confirm, stats):
    """独立检查短答的末音。切片与重复只用于复听，绝不拼回原声或改变时间轴。"""
    import torch
    from pypinyin import lazy_pinyin

    edits = {}
    for i, alone in _ending_candidates(lines, overlaps):
        row = lines[i]
        raw = audio[row["start_ms"]*16:row["end_ms"]*16]
        signal = torch.as_tensor(raw, dtype=torch.float32, device=device)
        if not signal.is_cuda:
            raise RuntimeError("尾音复听需要 CUDA")
        if len(signal) != (row["end_ms"]-row["start_ms"])*16 or not .001 <= signal.abs().max() <= 1:
            continue
        heard, = _aed_votes(confirm, i, [raw])
        stamps = heard.get("timestamp") or []
        other = heard["text"]
        if (not re.fullmatch(r"[\u3400-\u9fff]{3,5}", other) or len(stamps) != len(other)
                or not .60 <= (heard.get("confidence") or 0) <= 1
                or not _spoken_during_reply(heard, 0, len(signal)/16)
                or stamps[-1][2]*16000 > len(signal)):
            continue
        onset = round(stamps[-1][1]*16000)
        if onset < (alone+60)*16 or (stamps[-2][1]+stamps[-2][2])*500 < alone:
            continue
        signal = signal * (.8 / signal.abs().max())
        rms = signal.unfold(0, 160, 160).square().mean(1).sqrt()
        active = (rms > .10*rms.max()).nonzero().flatten()
        end = (int(active[-1])+1)*160
        if end > len(signal)-480 or onset >= end or stamps[-1][2]*16000 < end-480:
            continue
        text = row["text"].rstrip("。！")
        mark = row["text"][len(text):]

        def padded(clip):
            return torch.nn.functional.pad(clip, (1920, 1920)).cpu().numpy()

        if text.endswith("了") and "，" not in text and text == other:
            if not 240*16 <= end-onset <= 320*16 or end-260*16 < alone*16:
                continue
            # 去掉词组上下文，重复播放同一小段，另用单次和三次元音核对韵母。
            tails = [signal[end-ms*16:] for ms in (260, 220)]
            clips = [padded(t.repeat(3)) for t in tails]
            vowel = signal[end-180*16:]
            clips.extend([padded(vowel), padded(vowel.repeat(3))])
            votes = infer([(clip, "") for clip in clips])
            independent = _aed_votes(confirm, i, [padded(t) for t in tails] + clips[2:])
            if _particle_vote(votes, independent, lazy_pinyin):
                edits[i] = text[:-1] + "啦" + mark
        elif (_glide_conflict(text, other, lazy_pinyin) and heard["confidence"] < .85
              and _fading_tail(signal, onset, end)):
            # 完整音频加留白后也应只在尾部摇摆。两个裁剪点须由两引擎独立确认。
            clips = [padded(signal[:onset+dt*16]) for dt in (0, 30)]
            votes = infer([(clip, "") for clip in [padded(signal), *clips]])
            if len(votes) != 3:
                raise ValueError("尾音复听结果不完整")
            if _glide_vote(text, other, votes, _aed_votes(confirm, i, clips)):
                edits[i] = other[:-1] + mark
    stats["ending_edits"] = len(edits)
    return edits


def _syllable_groups(lines, overlaps):
    """中文长句后的弱外语单音或误切成微段的单音，只复听完整发声。"""
    if len({s["spk"] for s in lines}) != 2:
        return
    groups = list(_isolated_groups(lines))
    for left, group in zip(groups, groups[1:]):
        if len(left) != 1 or len(group) > 3:
            continue
        lead, reply = lines[left[0]], lines[group[0]]
        a, b = _span(lines, group)
        if (not 300 <= b-a <= 700 or not 400 <= a-lead["end_ms"] <= 1500
                or not 2700 <= lead["end_ms"]-lead["start_ms"] <= 9000
                or lead["spk"] == reply["spk"] or lead.get("language") != "Chinese"
                or not .95 <= (lead.get("confidence") or 0) <= 1
                or any(s.get("silent") or s["spk"] is None or s["end_ms"] <= s["start_ms"]
                       or {"review_text", "review_spk", "review_conflict", "raw_text"} & s.keys()
                       for s in [lead, *(lines[k] for k in group)])
                or any(x < b and y > lead["start_ms"] for x, y in overlaps)):
            continue
        if len(group) == 1:
            if (reply.get("language") in (None, "Chinese") or not 0 < (reply.get("confidence") or 0) < .9
                    or not re.fullmatch(r"[A-Za-z]{1,3}[.!?]?", reply["text"])):
                continue
        elif (reply.get("language") != "Chinese" or not _one_char(reply["text"])
              or reply["end_ms"]-a < 200 or lines[group[-1]]["spk"] != reply["spk"]
              or any(not 0 <= lines[v]["start_ms"]-lines[u]["end_ms"] <= 40
                     or lines[v]["end_ms"]-lines[v]["start_ms"] > 180
                     or (lines[v]["text"] and not _one_char(lines[v]["text"]))
                     for u, v in zip(group, group[1:]))):
            continue
        yield lead, group[0], a, b


def _single_vote(lead, old, votes, independent, pinyin):
    if len(votes) != 3 or len(independent) != 2:
        return None
    word = _words(votes[1]["transcription"])
    joint = _words(lead) + word
    if (not _one_char(word) or word == _words(old) or word in _words(lead)
            or not all(_words(v["transcription"]) == target and .95 <= (v.get("confidence") or 0) <= 1
                       for v, target in zip(votes, (joint, word, word)))):
        return None
    full, short = independent
    if _one_char(old):
        if (pinyin(_words(old)) != pinyin(word) or full["transcription"] != joint
                or not .95 <= (full.get("confidence") or 0) <= 1):
            return None
    elif (full["transcription"] not in (joint, _words(lead)) or not .95 <= (full.get("confidence") or 0) <= 1
          or not .30 <= (short.get("confidence") or 0) <= 1):
        return None
    if short["transcription"] == word:
        return word + "。"


def review_syllables(lines, overlaps, audio, device, infer, confirm, stats):
    import torch
    from pypinyin import lazy_pinyin

    result = {}
    for lead, i, a, b in _syllable_groups(lines, overlaps):
        joint = audio[lead["start_ms"]*16:b*16]
        signal = torch.as_tensor(audio[a*16:b*16], dtype=torch.float32, device=device)
        if not signal.is_cuda:
            raise RuntimeError("单音复听需要 CUDA")
        peak = signal.abs().max()
        if not .001 <= peak <= 1:
            continue
        signal = signal * (.8 / peak)
        rms = signal.unfold(0, 160, 160).square().mean(1).sqrt()
        active = (rms > .08*rms.max()).nonzero().flatten()
        if not len(active) or not 20 <= int(active[-1]-active[0])+1 <= 55:
            continue
        clip = signal.cpu().numpy()
        cropped = clip[int(active[0])*160:(int(active[-1])+1)*160]
        # 短外语误判常伴随首尾截断。只给单独解码的片段留静音，联听保留原声。
        if lines[i].get("language") != "Chinese":
            clip = torch.nn.functional.pad(signal, (1920, 1920)).cpu().numpy()
        votes = infer([(joint, ""), (clip, ""), (clip, lead["text"])])
        if len(votes) == 3 and _one_char(votes[1]["transcription"]):
            text = _single_vote(lead["text"], lines[i]["text"], votes,
                                _aed_votes(confirm, i, [joint, cropped]), lazy_pinyin)
            if text:
                result[i] = text
    stats["syllable_edits"] = len(result)
    return result


def review_isolated(lines, overlaps, audio, device, infer, confirm, embeddings, stats):
    """独立短句的可选复核。没有足够证据时保留原始文字和归属。"""
    words, turns, anchors = isolated_candidates(lines, overlaps)
    stats.update(word_candidates=len(words), speaker_candidates=len(turns))
    texts, speakers, pending = {}, {}, []
    if words:
        import torch
        from pypinyin import lazy_pinyin

    for i in words:
        old = _words(lines[i]["text"])
        sounds = lazy_pinyin(old)
        if len(sounds) != 2 or not sounds[0].endswith("ng") or not sounds[1].startswith(("g", "k")):
            continue
        a, b = _span(lines, [i])
        clip = audio[16*a:16*b]
        signal = torch.as_tensor(clip, dtype=torch.float32, device=device)
        if not signal.is_cuda:
            raise RuntimeError("复听需要 CUDA")
        rms = signal.unfold(0, 160, 160).square().mean(1).sqrt().tolist()
        bounds = _one_syllable(rms)
        windows = [clip[x:y] for x, y in bounds]
        if len(windows) != 2:
            continue
        # 与分离复听统一峰值。独立引擎仍读原音量，避免共用增益错误。
        probe = signal * (.8 / signal.abs().max())
        votes = infer([(probe[x:y].cpu().numpy(), "") for x, y in bounds])
        if len(votes) != 2:
            raise ValueError("短句双边界复听结果不完整")
        if _words(votes[0]["transcription"]) != _words(votes[1]["transcription"]):
            continue
        if _syllable_vote(old, votes + _aed_votes(confirm, i, windows), lazy_pinyin):
            texts[i] = votes[0]["transcription"]
    for ids, whole, spoken in turns:
        current = lines[ids[0]]["spk"]
        if (confirm is None or len(anchors) != 2 or current not in anchors
                or min(map(len, anchors.values())) < 3):
            continue
        a, b = whole
        clip = audio[16*a:16*b]
        original = "".join(_words(lines[i]["text"]) for i in ids)
        votes = infer([(clip, "")])
        if len(votes) != 1:
            raise ValueError("独立短句复听结果数量不符")
        if not re.fullmatch(original + r"[。！？]?", votes[0]["transcription"]):
            continue
        votes = votes + _aed_votes(confirm, ids[0], [clip])
        if _verified_pair(votes, (original, original), "transcription"):
            pending.append((ids, current, whole, spoken))
    for ids, owner in _check_owners(pending, anchors, embeddings).items():
        speakers.update(dict.fromkeys(ids, owner))
        # 只去掉误切处的句末标点，由可读稿按同人相邻规则拼接，保留各段时间戳。
        for i in ids[:-1]:
            texts[i] = lines[i]["text"].rstrip("，。！？、,.!? ")
    stats.update(text_edits=len(texts), speaker_edits=len(speakers))
    return texts, speakers
