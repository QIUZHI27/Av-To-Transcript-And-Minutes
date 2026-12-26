#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""minutes_eval.py — 纪要质量评测基准（可重跑门禁，零依赖、零网络）。

为什么单独做一层：`validate_minutes.py` 判的是「结构是否合规」（有没有缺节、
待办表列名对不对、禁用标注在不在），它不回答「这份纪要质量如何」。
两者是不同的闸门——结构全对但满篇编造的稿子照样能过结构校验。

本层只做能机械判定的指标，每条指标都能从原文与纪要的文本对照中算出，
不依赖大模型打分（不可复现）也不依赖人工标注（跑不了 CI）：

  忠实度类
    fact_coverage       纪要里的数字有多少能在原文找到          越高越可信
    invented_numbers    原文里找不到的数字个数                  应为 0
    owner_groundedness  行动项责任人能在原文找到的比例            应为 1.0

  覆盖度类
    decision_density    原文每千字对应几条决策                  过低=漏判定
    action_density      原文每千字对应几条行动项                过低=漏提取
                        （只对确有明确分工的会议判断是否漏提取）
    section_presence    必填节齐全度                            应为 1.0

  结构类
    owner_filled        行动项表责任人非「待定」的比例            仅供参考，不设门槛
    due_filled          行动项表完成时间非「待定」的比例          仅供参考，不设门槛

刻意不做的：语义忠实度（「这句话有没有曲解原意」）、语用错误分类
（过度自信转述 / 无依据量化 / 说话人张冠李戴，见 MeetingProbe 的失败 taxonomy）。
这三类必须读语义，机械判定会把「同义改写」误判成编造，把正确转述误判成幻觉。
留作人工抽检项，写在报告的 unjudged 字段里，不参与门禁。

跑法：
  python tools/minutes_eval.py <纪要.md|docx> --source <会议原文.md>
  python tools/minutes_eval.py <纪要> --source <原文> --json 报告.json
  python tools/minutes_eval.py --selftest
  python tools/minutes_eval.py <纪要> --source <原文> --gate   # 低于门槛则退出码 1
"""
import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent


def _load_validator():
    """复用 validate_minutes 的解析层，避免第二套解析器漂移。"""
    from minutes_quality import _load_validator as _lq
    return _lq()


# 门禁门槛。数字来自 2026-11-18 首轮对真实素材的实测基线，改动前先看是否有回归数据支撑。
GATES = {
    "invented_numbers_max": 0,       # 编造数字：零容忍，原文没有就是没有
    "owner_groundedness_min": 0.8,   # 责任人溯源：允许少量转写变体差异
    "fact_coverage_min": 0.5,        # 数字覆盖：纪要里的数字至少一半有出处
    "section_presence_min": 1.0,     # 必填节：必须齐全
    # 出处覆盖率：待办表中有多少行标了可溯源的「出处：」。
    # 六列旧稿没有出处列，重跑老稿会落在门槛下——这是提示补标，不是判它错。
    "source_coverage_min": 0.8,
}

# 骨架识别用：出现其中任一节就按会议纪要口径评。含「待办事项」是为了认历史稿——
MEETING_SECTIONS = ("会议结论", "关键决策", "待办事项", "会议内容")
# 以下常量用于兼容旧版纪要。
# 历史叙述式纪要只需两节。新版六节及表头直接使用纪要技能的章节配置。
MEETING_REQUIRED = ("会议结论", "会议内容")
# 通用总结（访谈/播客/讲座）的必填节，见 SKILL.md「通用骨架」。
GENERIC_REQUIRED = ("核心结论", "关键要点", "内容详情")
NUM_RE = re.compile(r"\d+(?:[.,]\d+)*\s*[%％]?")

# 中文数字：转写稿里价格与数量常用「十三四块」「十五六块」这类写法，
# 纪要整理时会被写成阿拉伯数字「13 元至 16 元」。只比对阿拉伯数字会把这种
# 正常转写形态误判成编造（2026-11-18 实测：一份真实纪要因「16」被误报）。
CN_DIGIT = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
            "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
CN_NUM_SEQ = re.compile(r"[零一二三四五六七八九十百千万亿两]{1,6}")


def _cn_to_values(seq: str) -> set:
    """把一段中文数字串展开成可能的阿拉伯数字集合（保守展开，宁宽不漏）。

    只处理会议记录里真正会出现的两类：
      - 确定值：「二十」→20、「十六」→16、「三百」→300
      - 模糊相邻：「十五六」→15/16、「十三四」→13/14、「三五十」→30/40/50/35/50
    宁宽不漏的理由：本指标要抓的是「原文根本没提过这个数」，「十五六块」写成
    「15 元至 16 元」是忠实整理而非编造，误判会让人不信这个门禁。
    """
    out = set()
    if not seq:
        return out
    # 十位以上：X十Y / X十 / 十Y / 十
    m = re.fullmatch(r"([一二三四五六七八九两])?十([一二三四五六七八九两])?", seq)
    if m:
        tens = CN_DIGIT[m.group(1)] if m.group(1) else 1
        if m.group(2):
            out.add(tens * 10 + CN_DIGIT[m.group(2)])
        else:
            out.add(tens * 10)
        return out
    # 带「百/千/万」的整值
    m = re.fullmatch(r"([一二三四五六七八九两])?([百千万亿])", seq)
    if m:
        base = CN_DIGIT[m.group(1)] if m.group(1) else 1
        out.add(base * {"百": 100, "千": 1000, "万": 10000, "亿": 100000000}[m.group(2)])
        return out
    # 单个汉字数字
    if len(seq) == 1 and seq in CN_DIGIT:
        out.add(CN_DIGIT[seq])
        return out
    # 模糊串：逐位取数字，并补「十位组合」——「十五六」→ 15,16；「三五十」→ 30,35,40,50
    vals = [CN_DIGIT[c] for c in seq if c in CN_DIGIT]
    if vals:
        out.update(vals)
        # 若串里出现「十」，把其前后数字按十位组合展开
        if "十" in seq:
            for i, c in enumerate(seq):
                if c != "十":
                    continue
                prev = CN_DIGIT.get(seq[i - 1]) if i > 0 else 1
                prev = 1 if prev is None else prev
                out.add(prev * 10)
                if i + 1 < len(seq):
                    nxt = CN_DIGIT.get(seq[i + 1])
                    if nxt is not None:
                        out.add(prev * 10 + nxt)
                        # 相邻位再补一个（「十五六」的 16）
                        if i + 2 < len(seq):
                            n2 = CN_DIGIT.get(seq[i + 2])
                            if n2 is not None:
                                out.add(prev * 10 + n2)
                else:
                    out.add(prev * 10)
            # 「三五十」这类（十之前连续两位数字）：十之前的每一位都可能是十位（30/40），
            # 十（读作 50）本身也是一个可能值。只取十之前的数字，不能把十之后的算进来——
            # 那样「十五六」会被展开成 50/55/56，「十五六块」根本不可能指 56 元。
            ten_at = seq.index("十")
            for h in [CN_DIGIT[c] for c in seq[:ten_at] if c in CN_DIGIT]:
                out.add(h * 10)
        # 「三十四」这类未带「十」的连写（罕见）按整体十位组合兜底
        if len(vals) == 2 and "十" not in seq:
            out.add(vals[0] * 10 + vals[1])
    return out


def _cn_numbers(text: str) -> set:
    """中文数字展开统一走校验器实现，避免两个工具各写一套再生漂移。"""
    mod = _load_validator()
    return mod.cn_numbers(text)


def _norm_num(s: str) -> str:
    """数字归一：去千分位与空格，统一百分号。用于跨文本比对。"""
    return re.sub(r"[,\s]", "", s).rstrip("%％")


def _strip_timestamps(text: str) -> str:
    """剥掉时间戳，方括号与圆括号两种写法都剥。

    源文用 `[00:12]`，而摘要稿在引述时会写成 `（00:15）`——只剥方括号的话，
    稿件的 `01、38、54` 会被当成编造数字（实测：一份纯中文稿被判 12 条编造）。
    这个坑在 validate_minutes.py 里已分两处修过，这里统一成一条正则。
    """
    stamp = r"(?:\d{1,3}:)?\d{1,3}:\d{2}(?:[.,]\d{1,3})?"
    return re.sub(rf"[\[（(]?(?<!\d){stamp}(?:\s*(?:-->|[-–—至])\s*{stamp})?[\]）)]?", " ", text)


def _numbers(text: str) -> set:
    return {_norm_num(x) for x in NUM_RE.findall(text)}


# 只对有明确上下文的事实做二次比对。找不到可比语境时留给人工复核。
_OBJECT = re.compile(r"预算|折扣|毛利率|净利率|增长率|销售额|库存周转率|单价|数量|成本|利润|营收|税率|交期")
_UNIT = re.compile(r"[%％]|个百分点|个点|[亿万千]?元|[亿万千]|公斤|吨|米|件|套|台|箱|份|人|天|周|小时")
_ASSIGNMENT = re.compile(
    r"(?:由|(?:^|[。；，、\n：:])\s*(?:[-*•]\s*)?(?!由))"
    r"((?:(?!由)[\u4e00-\u9fffA-Za-z]){2,6}?)"
    r"(?:在[^。；，\n]{1,18}?前)?(?:来)?(负责|跟进|执行|牵头|落实|核对|提交|完成|安排)"
    r"([^。；，\n]{0,24})")


def _claims(text):
    """按分句提取数值、量纲、相邻业务对象，不用全文里的同值替其他指标背书。"""
    def percent(match):
        values = _cn_to_values(match[1])
        return f"{next(iter(values))}%" if len(values) == 1 else match[0]

    digits = "零一二三四五六七八九十百两"
    text = re.sub(rf"百分之([{digits}]+)(?![{digits}点])", percent, text)
    for clause in re.split(r"[，。；！？\n]", text):
        labels = list(_OBJECT.finditer(clause))
        for match in NUM_RE.finditer(clause):
            value = _norm_num(match.group())
            end = match.start() + len(match.group().rstrip(" \t%％"))
            unit = _UNIT.match(clause[end:].lstrip())
            unit = unit.group() if unit else ""
            unit = {"％": "%", "个点": "%", "万元": "万", "亿元": "亿", "千元": "千"}.get(unit, unit)
            nearest = min(labels, key=lambda m: min(abs(m.end()-match.start()), abs(m.start()-end)),
                          default=None)
            yield value, unit, nearest.group() if nearest else ""


def _context_issues(source, body):
    by_number = {}
    for value, unit, obj in _claims(source):
        by_number.setdefault(value, []).append((unit, obj))
    issues = set()
    for value, unit, obj in _claims(body):
        candidates = by_number.get(value, [])
        if not candidates:
            continue
        if all((unit and u and unit != u) or (obj and o and obj != o) for u, o in candidates):
            issues.add((value, f"{obj}{value}{unit}（单位或指标与原文不符）"))
    return sorted(issues)


def _assignments(content):
    """只提取明确分工，避免把“项目已经完成”等进度描述当成人名。"""
    for match in _ASSIGNMENT.finditer(content):
        name, verb, task = match.groups()
        if verb not in ("负责", "牵头", "跟进") and content[match.start(1)-1:match.start(1)] != "由":
            continue
        if name in {"会议", "本次", "后续", "双方", "各自", "大家", "全体", "待定", "尚未", "计划", "需要"}:
            continue
        if name.startswith(("会议", "本次", "下一步", "后续", "尽快", "已经", "继续", "按期")):
            continue
        yield name, task.strip(" 的了")


def _narrative_owners(source, content):
    # 同一发言约定多项分工时，先查明文分工，再按含该任务的发言范围查。
    turns = re.split(r"\n(?=\s*\[\d+:)", source)
    assignments = list(_assignments(source))
    found, issues = [], []
    for name, task in _assignments(content):
        explicit = {n for n, t in assignments if t == task and len(t) >= 2}
        scoped = [turn for turn in turns if len(task) >= 2 and task in turn]
        ok = name in explicit if explicit else any(name in turn for turn in (scoped or turns))
        found.append(ok)
        if not ok:
            issues.append(f"{name}（{task or '分工'}，请复核责任人）")
    return found, issues


def _body_without_list_numbers(data: dict) -> str:
    """拼出用于数字统计的正文，剔掉结构性序号。

    待办表的「序号」列与决策列表的「1. 」前缀都是排版产物，不是事实数据。
    不剔的话，一份完全干净的三条待办纪要会被判出三个「编造数字」（实测踩过）——
    原文里当然没有「1」「2」「3」这种孤立序号。
    """
    sections = data.get("sections") or {}
    chunks = []
    for key, text in sections.items():
        if key in ("待办事项", "待办任务表"):
            # 待办表整节跳过：它的数字全在表格的序号列里，任务本体已在 action_items 中
            # 单独参与责任人溯源；数字层面的核对交由待办正文里的数字各自判断。
            continue
        # 去掉行首列表序号（"1. " / "1）"）与表格前的序号列
        cleaned = re.sub(r"(?m)^\s*\d+[.、)]\s+", "", text)
        chunks.append(cleaned)
    # 待办表的任务描述仍要参与数字核对（任务里可能写「3000 万」这类关键数字），
    # 但只取 task 与 note 字段，不取 id；note 里的「出处：00:20 张三」是定位锚点
    # 不是事实数据，先剥掉再计数——否则每份带出处的合格纪要都会被判编造数字。
    for it in data.get("action_items") or []:
        chunks.append(str(it.get("task") or ""))
        chunks.append(re.sub(r"出处[：:][^；;|]*", "", str(it.get("note") or "")))
    return "\n".join(chunks)


def evaluate(minutes_path: Path, source_text: str) -> dict:
    """算全部指标，返回 {metrics, verdict, unjudged}。"""
    mod = _load_validator()
    data = mod.export_structured(minutes_path)
    sections = data.get("sections") or {}
    items = data.get("action_items") or []
    decisions = data.get("decisions") or []

    # 章节名决定用哪套必填节：本工具原有的四项必填节只对会议纪要成立。
    # 访谈/播客/讲座走通用骨架（核心结论/关键要点/内容详情），套会议口径会把
    # 合格的总结判成「必填节齐全度 0」直接 fail（实测踩到）。
    is_meeting = any(k in sections for k in MEETING_SECTIONS)
    required = MEETING_REQUIRED if is_meeting else GENERIC_REQUIRED
    is_agenda = data.get("document_kind") == "agenda"
    if is_agenda:
        required = mod._kind_required("agenda")

    # 时间戳、说话人编号和标题中的日期均不属于发言事实。
    spoken = re.sub(r"(?m)^#\s*会议原文[：:].*$", "", source_text or "")
    spoken = re.sub(r"说话人\s*\d+(?=[：:])", "说话人", spoken)
    src_clean = mod._strip_dates(_strip_timestamps(spoken))
    src_nums = _numbers(src_clean)
    src_tokens = set(NUM_RE.findall(src_clean))
    src_cn = _cn_numbers(src_clean)      # 中文数字（「十五六」→ 15/16）
    src_all = src_nums | src_cn

    # 纪要做数字统计时剔掉结构性序号（待办表序号列、决策列表前缀），只看事实内容
    body = _body_without_list_numbers(data)
    if is_agenda:
        body = mod.strip_agenda_numbering(body)
    # 稿件侧同样要剥时间戳：访谈/播客稿的引述会带「（00:15）」这类锚点，
    # 不剥的话 01、38、54 全被当成编造数字（实测：一份中文稿被判 12 条编造）。
    body = _strip_timestamps(body)
    # 日期必须先剥离再统计数字：校验器早已这么做（`_strip_dates`），这里原本没做，
    # 于是「11 月 21 日」的 11 与 21 被判成编造数字、数字溯源率被压低到 0.33（实测）。
    # 两个工具口径必须一致，所以直接复用校验器的函数，不另写一套。
    body = mod._strip_dates(body)
    out_nums = _numbers(body)
    invented = sorted(n for n in out_nums if n not in src_all and n not in src_tokens)

    mismatches = _context_issues(src_clean, body)
    issues = [message for _, message in mismatches]
    unmatched = set(invented) | {value for value, _ in mismatches}
    fact_coverage = len(out_nums - unmatched) / len(out_nums) if out_nums else None

    owners = [it.get("owner", "") for it in items]
    real_owners = [o for o in owners
                   if o and o not in {"待定", "未指定", "全体", "大家", "—", "-"}]
    grounded = [o for o in real_owners if o in src_clean]
    matches, owner_issues = _narrative_owners(spoken, sections.get("会议内容", "")) if not items else ([], [])
    if is_agenda:
        # 责任人与协办人分列，不能因为两人都参会就放过明确的对调。
        assigned = list(_assignments(spoken))
        grounded = []
        for item in items:
            name, task = item.get("owner"), item.get("task")
            if name not in real_owners:
                continue
            expected = {n for n, t in assigned if t and t == task}
            if name in src_clean and (not expected or name in expected):
                grounded.append(name)
            else:
                owner_issues.append(f"{name}（{task}，请复核责任人）")
    owner_count = len(real_owners) + len(matches)
    owner_groundedness = (len(grounded) + sum(matches)) / owner_count if owner_count else None

    src_len_k = max(len(src_clean) / 1000.0, 1e-6)
    present = [k for k in required if (sections.get(k) or "").strip()]
    section_presence = len(present) / len(required)

    # 出处覆盖率：备注标了「出处：」的行，锚点要能在原文里找到。
    # 这是「行动项是否编造」的机械代理指标——最前沿模型的典型失效正是编造行动项。
    # 比对前两边都归一化（去空白与标点）：原文 `[00:20] 李四：` 与锚点 `00:20 李四`
    # 差一对括号一个冒号，不归一化就永远匹配不上。
    src_flat = mod.norm_anchor(source_text or "")
    anchored = [it for it in items if (it.get("source") or "")]
    grounded_anchors = [it for it in anchored
                        if mod.norm_anchor(it["source"]) in src_flat]
    # 六列交付表无需在备注写内部出处。工作稿已写出处时仍校验锚点。
    source_coverage = len(grounded_anchors) / len(items) if items and (anchored or not is_agenda) else None
    # 状态填充率：跨会跟踪能不能用，全看这一列有没有填。
    status_filled = (sum(1 for it in items if (it.get("status") or "") not in ("", "待定"))
                     / len(items)) if items else None

    metrics = {
        "invented_numbers": len(invented),
        "invented_number_list": invented[:10],
        "fact_coverage": round(fact_coverage, 3) if fact_coverage is not None else None,
        "owner_groundedness": round(owner_groundedness, 3) if owner_count else None,
        "source_coverage": round(source_coverage, 3) if source_coverage is not None else None,
        "n_narrative_owners": len(matches),
        "context_issues": issues[:10],
        "owner_issues": owner_issues[:10],
        "status_filled": round(status_filled, 3) if items and not is_agenda else None,
        "decision_density": round(len(decisions) / src_len_k, 2),
        "action_density": round(len(items) / src_len_k, 2),
        "section_presence": round(section_presence, 3),
        "owner_filled": round(len(real_owners) / len(owners), 3) if owners else None,
        "due_filled": round(
            sum(1 for it in items if (it.get("due") or "") not in ("", "待定"))
            / len(items), 3) if items else None,
        "n_action_items": len(items),
        "n_decisions": len(decisions),
        "src_chars": len(src_clean),
    }

    def threshold(key):
        value = metrics[key]
        return value >= GATES[key + "_min"] if value is not None else None

    checks = {
        "invented_numbers": metrics["invented_numbers"] <= GATES["invented_numbers_max"],
        "owner_groundedness": threshold("owner_groundedness"),
        "fact_coverage": threshold("fact_coverage"),
        "number_context": not issues,
        "section_presence": metrics["section_presence"] >= GATES["section_presence_min"],
        "source_coverage": threshold("source_coverage"),
    }
    if is_agenda:
        checks["agenda_structure"] = data.get("document_status") != "failed"
    verdict = "fail" if False in checks.values() else "pass"

    return {
        "schema_version": 3,
        "minutes": str(minutes_path),
        "metrics": metrics,
        "checks": checks,
        "gates": GATES,
        "verdict": verdict,
        # 机械判定不覆盖的维度，明确列出以免被误读成「已评估且通过」
        "unjudged": [
            "语义忠实度：是否曲解原意（需读语义，机械判定会误伤同义改写）",
            "无依据量化：把原文的模糊表述写成精确数字（需读语义）",
            "语用过信：把推测写成事实（需读语义）",
            "状态真实性：待办标「进行中」是否属实（需与上期表格对照）",
        ],
        # 已由校验器下沉为机检的语义项，在此声明避免与 unjudged 混淆
        "downgraded": [
            "说话人归属：按「出处锚点 vs 责任人」近似判定，校验器出 WARN，不进本门禁",
        ],
    }


def render_report(rep: dict) -> str:
    m = rep["metrics"]
    g = rep["gates"]
    def metric(label, key):
        value = m[key]
        if value is None:
            return f"{label}　未评估（无可核对项）"
        return f"{label}　{value}　≥{g[key + '_min']}　{'PASS' if rep['checks'][key] else 'FAIL'}"

    rows = [
        "指标                        值        门槛        结论",
        "-" * 60,
        f"编造数字                    {m['invented_numbers']:<9}"
        f"≤{g['invented_numbers_max']:<10}"
        f"{'PASS' if rep['checks']['invented_numbers'] else 'FAIL'}",
        metric("数字溯源率", "fact_coverage"),
        metric("责任人溯源率", "owner_groundedness"),
        f"数字与单位错配　{'、'.join(m['context_issues']) or '未发现'}",
        f"必填节齐全度                {m['section_presence']:<9}"
        f"≥{g['section_presence_min']:<10}"
        f"{'PASS' if rep['checks']['section_presence'] else 'FAIL'}",
        metric("行动项出处覆盖率", "source_coverage"),
        "-" * 60,
        f"参考项（不设门槛）：决策 {m['n_decisions']} 条（密度 {m['decision_density']}/千字）、"
        f"行动项 {m['n_action_items']} 条（密度 {m['action_density']}/千字）",
    ]
    if rep["checks"].get("agenda_structure") is False:
        rows.append("会议纪要结构不合格，请复核七项会议信息、章节、议题和六列待办表。")
    if m["n_action_items"] == 0:
        rows.append("本稿没有待办任务，表格填写率未评估。")
    else:
        status = f"、状态填写率 {m['status_filled']:.0%}" if m["status_filled"] is not None else ""
        rows.append(f"责任人填写率 {m['owner_filled']:.0%}、完成时间填写率 {m['due_filled']:.0%}{status}")
    if m["invented_number_list"]:
        rows.append(f"编造数字明细：{'、'.join(m['invented_number_list'])}")
    rows.extend(m["owner_issues"])
    rows.append("")
    rows.append("未评估（需人工或语义判断）：")
    for u in rep["unjudged"]:
        rows.append(f"  - {u}")
    if rep.get("downgraded"):
        rows.append("已下沉为机检（校验器 WARN 级，不进本门禁）：")
        for d in rep["downgraded"]:
            rows.append(f"  - {d}")
    return "\n".join(rows)


def selftest() -> int:
    """自检：造一份含已知缺陷的纪要，验证每类指标都能被抓到。

    与 minutes_quality.py 同一口径：技能是独立仓库，本仓不携带副本，
    「技能未安装」是合法部署形态（CI 就是这种）。此时本工具的全部指标都依赖
    技能解析层，无从验证，跳过并说明；能判失败的只有「技能在但功能不对」。
    """
    fails = []

    def ck(name, cond, detail=""):
        print(f"  {'PASS' if cond else 'FAIL'} {name}" + (f"  {detail}" if not cond else ""))
        if not cond:
            fails.append(name)

    from minutes_quality import _skill_dir
    if _skill_dir() is None:
        print("SELFTEST SKIP（未安装独立纪要技能，未运行指标断言）")
        return 0
    _load_validator()

    src = ("[00:10] 张三：这次要 3000 万的销售额。\n"
           "[00:20] 李四：毛利率定在 18 个点。\n")
    good = """# 会议纪要：测试

## 会议基本信息

会议主题：测试

## 会议结论

本次确定 3000 万销售额目标。

## 关键决策

1. 确定销售额目标为 3000 万。

## 待办事项

| 序号 | 待办事项 | 责任人/责任部门 | 完成时间 | 优先级 | 状态 | 备注 |
|---|---|---|---|---|---|---|
| 1 | 核对毛利率口径 | 李四 | 11 月 20 日 | 高 | 未开始 | 优先级未明示；出处：00:20 李四 |

## 会议内容

### 议题

会上确认销售额 3000 万，毛利率 18 个点。
"""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "good.md"
        p.write_text(good, encoding="utf-8")
        rep = evaluate(p, src)
        ck("干净稿判 pass", rep["verdict"] == "pass", str(rep["checks"]))
        ck("无编造数字", rep["metrics"]["invented_numbers"] == 0,
           str(rep["metrics"]["invented_number_list"]))
        ck("责任人已溯源", rep["metrics"]["owner_groundedness"] == 1.0)

        # 编造数字：9 亿在原文完全不存在
        bad = good.replace("毛利率 18 个点", "毛利率 18 个点，明年做到 9 亿")
        p2 = Path(td) / "bad.md"
        p2.write_text(bad, encoding="utf-8")
        rep2 = evaluate(p2, src)
        ck("编造数字被抓", rep2["metrics"]["invented_numbers"] >= 1,
           str(rep2["metrics"]["invented_number_list"]))
        ck("编造数字判 fail", rep2["verdict"] == "fail")
        ck("编造数字进明细", "9" in rep2["metrics"]["invented_number_list"],
           str(rep2["metrics"]["invented_number_list"]))

        # 责任人不在原文：王五从没出现
        bad_owner = good.replace("| 李四 |", "| 王五 |")
        p3 = Path(td) / "bad_owner.md"
        p3.write_text(bad_owner, encoding="utf-8")
        rep3 = evaluate(p3, src)
        ck("责任人未溯源被判 0", rep3["metrics"]["owner_groundedness"] == 0.0,
           str(rep3["metrics"]["owner_groundedness"]))
        ck("责任人未溯源判 fail", rep3["verdict"] == "fail")

        # 时间戳不得为编造数字背书：[00:20] 里的 20 不能被当成出处
        ts_src = "[00:20] 张三：销售额 3000 万。\n"
        ts_md = good.replace("毛利率 18 个点", "发了 20 台货")
        p4 = Path(td) / "ts.md"
        p4.write_text(ts_md, encoding="utf-8")
        rep4 = evaluate(p4, ts_src)
        ck("时间戳不给数字背书", rep4["verdict"] == "fail"
           and rep4["metrics"]["invented_number_list"] == ["20"],
           str(rep4["metrics"]["invented_number_list"]))

        # 缺节：删掉真正必填的「会议内容」。
        # 不能再用「关键决策」做反例——它自技能 v1.18 起是条件节（无决议整节删除合法），
        # 删掉它不该扣分。这条用例随必填口径一起改，否则测的是旧规则。
        missing = good.replace("## 会议内容", "## 其他内容")
        p5 = Path(td) / "missing.md"
        p5.write_text(missing, encoding="utf-8")
        rep5 = evaluate(p5, src)
        ck("缺必填节被扣分", rep5["metrics"]["section_presence"] < 1.0,
           str(rep5["metrics"]["section_presence"]))

        # 反向：删掉条件节「关键决策」不得扣分
        cond = good.replace("## 关键决策", "## 其他内容")
        p6 = Path(td) / "conditional.md"
        p6.write_text(cond, encoding="utf-8")
        rep6 = evaluate(p6, src)
        ck("删条件节不扣分", rep6["metrics"]["section_presence"] == 1.0,
           str(rep6["metrics"]["section_presence"]))

        # 历史叙述稿的分工写进会议内容，不含待办表。
        # 这类稿必须能判 pass，且行动项相关指标按无表形态计（不是漏提取）。
        legacy_style = """# 会议纪要：历史稿

## 会议基本信息

会议主题：历史稿
会议时间：2026-12-07
会议性质：工作推进

## 会议结论

本次确定 3000 万销售额目标。

## 会议内容

### 销售目标

会议明确由李四在 2026-12-20 前核对毛利率口径，目标销售额 3000 万。
"""
        p7 = Path(td) / "legacy_style.md"
        p7.write_text(legacy_style, encoding="utf-8")
        rep7 = evaluate(p7, src)
        ck("无待办表历史稿判 pass", rep7["verdict"] == "pass", str(rep7["checks"]))
        ck("无待办表历史稿行动项为 0", rep7["metrics"]["n_action_items"] == 0,
           str(rep7["metrics"]["n_action_items"]))
        ck("无待办表历史稿必填节齐全", rep7["metrics"]["section_presence"] == 1.0,
           str(rep7["metrics"]["section_presence"]))

    print("SELFTEST", "PASS" if not fails else f"FAIL（{len(fails)} 项）")
    return 0 if not fails else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="纪要质量评测基准")
    ap.add_argument("file", nargs="?", help="纪要 md/docx")
    ap.add_argument("--source", required=False, help="会议原文（用于数字与责任人溯源）")
    ap.add_argument("--json", dest="json_path", default=None, help="报告落盘路径")
    ap.add_argument("--gate", action="store_true", help="不达标时退出码 1（CI 用）")
    ap.add_argument("--selftest", action="store_true")
    ns = ap.parse_args(argv)

    if ns.selftest:
        return selftest()
    if not ns.file:
        ap.error("需要纪要文件，或 --selftest")
    path = Path(ns.file)
    if not path.is_file():
        print(f"文件不存在：{path}", file=sys.stderr)
        return 2
    if not ns.source:
        ap.error("质量评测需要 --source 会议原文（没有原文就无法判断数字与责任人是否编造）")
    from minutes_quality import read_source_text
    try:
        rep = evaluate(path, read_source_text(Path(ns.source)))
    except (OSError, ValueError) as exc:
        print(f"评测失败：{exc}", file=sys.stderr)
        return 2
    print(render_report(rep))
    if ns.json_path:
        Path(ns.json_path).write_text(json.dumps(rep, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
        print(f"\n报告已写入：{ns.json_path}")
    if ns.gate and rep["verdict"] != "pass":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
