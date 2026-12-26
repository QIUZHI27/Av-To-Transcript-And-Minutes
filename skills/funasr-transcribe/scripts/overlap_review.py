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


def recover_short(lines, overlaps, audio, weights, device, infer, stats, confirm=None):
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
    return edits, alternatives, transfers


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


def isolated_candidates(lines, overlaps):
    """按原始时间轴筛出疑似误拆的双字词、分人碎段，以及独立的长句声纹样本。"""
    words, turns, anchors = [], [], defaultdict(list)
    speakers = {s["spk"] for s in lines}
    for group in _isolated_groups(lines):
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


def review_isolated(lines, overlaps, audio, device, infer, confirm, embeddings, stats):
    """独立短句的可选复核。没有足够证据时保留原始文字和归属。"""
    import torch
    from pypinyin import lazy_pinyin

    words, turns, anchors = isolated_candidates(lines, overlaps)
    stats.update(word_candidates=len(words), speaker_candidates=len(turns))
    texts, speakers, pending = {}, {}, []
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
        if len(anchors) != 2 or current not in anchors or min(map(len, anchors.values())) < 3:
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
