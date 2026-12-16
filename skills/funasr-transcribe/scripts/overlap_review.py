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
