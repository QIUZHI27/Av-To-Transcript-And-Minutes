#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_minutes_dup.py — 纪要跨节重复检测（出稿前自检）。

为什么要单独做这一层：`meeting-notes-expert` 的校验器只管结构合规（缺不缺节、
待办七列对不对），不管「同一件事有没有在几节各写一遍」。而重复恰恰是本项目
纪要最高频的返工原因——「会议结论」把全部决策复述一遍、「会议内容」再把
决策展开一遍，同一结论出现三次，读者读到第三遍就开始跳读。

实测一次 111 分钟素材：首版 4300 字 / 5 页，去重后 1943 字 / 4 页，信息一条没少。

判据：同一节的整句，若与另一节的整句高度重合，就是重复叙述。
用句子级字符 trigram 的 Jaccard 相似度判断，不依赖分词（中文分词器装不装
都能跑），也不做语义理解（那会把同义改写误判成重复）。

刻意不算重复的：
  - 任务索引：待办写「设计 20% 扣减名目」，待定写「名目尚未形成」——各管一件事
  - 表格行：信息来源就是正文，行与正文重合属正常

跑法：
  python tools/check_minutes_dup.py <纪要.md|docx>
  python tools/check_minutes_dup.py <纪要.md> --strict     # 有重复即退出码 1
  python tools/check_minutes_dup.py --selftest
"""
import argparse
import re
import sys
import tempfile
from pathlib import Path

# 参与比对的正文章节。「待办事项」是表格（仅历史稿还有），「会议基本信息」是字段区，都排除。
# 议程和任务表是索引，不与议题正文逐句互判。
CHECK_SECTIONS = ("会议目的", "会议内容摘要", "下次会议计划", "其他需要说明的事项",
                  "会议结论", "关键决策", "风险与顾虑", "待定与开放问题", "会议内容")

# 句子切分：句末标点与分号。中英标点都认。
SENT_SPLIT_RE = re.compile(r"[。；;！!？?]")

# 短句不参与比对：低于 12 字的句子多是过渡语（「会议明确如下。」这类），
# 撞车没有信息量；定 12 是因为「决定绩效考核实行全员覆盖」这类最短的有效决策句约 13 字。
MIN_SENT_LEN = 12

# 相似度阈值：containment ≥ 0.80 视为同一件事的重复叙述。
# 标定依据（真实素材实测）：「决策句被内容句包含」的形态 containment 在 0.85 以上；
# 同主题但不同事的句子（「考核组负责汇总」vs「考核组负责审批」）在 0.5 以下；
# 换了主谓的同义改写（「成立」→「设立」）约 0.4。
# 0.80 的效果是只抓「整句被复述」，不抓措辞不同的改写——后者读起来不像重复。
SIM_THRESHOLD = 0.80


def trigrams(text):
    """字符 3-gram 集合。中文短句的信息密度集中在三字组合上，比 2-gram 稳。"""
    s = re.sub(r"\s", "", text or "")
    return {s[i:i + 3] for i in range(len(s) - 2)}


def similarity(a, b):
    """两句的 trigram containment（交集 / 较短句的 trigram 数），0 到 1。

    为什么不用 Jaccard：重复叙述的典型形态是「决策句是内容句的子集」——
    内容节写「会议决定成立绩效考核组，落在综合办公室，组长由该办公室负责人担任」，
    决策节只写「决定成立绩效考核组，落在综合办公室」。Jaccard 会被长句拉低到 0.4，
    而 containment 接近 1.0，正好对上「一句包含了另一句的内容」这个真实形态。

    同义改写（「成立」→「设立」）containment 也会降到 0.4 左右——这类不属于
    「整句重复」，本工具不追求抓它：改写程度高到换了主谓，读者不会觉得读了两遍。
    """
    ta, tb = trigrams(a), trigrams(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def split_sections(text):
    """按 `## ` 切节，返回 [(节名, 节内文本)]。只留 CHECK_SECTIONS 里的节。"""
    out = []
    for block in re.split(r"^## ", text, flags=re.M)[1:]:
        name = block.split("\n", 1)[0].strip()
        name = re.sub(r"^[一二三四五六七八九十]+、\s*", "", name)
        if name in CHECK_SECTIONS:
            out.append((name, block))
    return out


def sentences_of(body):
    """取节内正文句子，跳过标题行、表格行、加粗引导标记。

    加粗引导（`**决定…。**`）整句就是决策本身，必须保留——它正是最常被内容节
    重复的东西。只剥掉 `**` 标记，不丢句子。
    """
    sents = []
    for line in body.splitlines()[1:]:          # 第 0 行是节名
        s = line.strip()
        if not s or s.startswith(("#", "|", "-")):
            continue
        s = s.replace("**", "")
        for part in SENT_SPLIT_RE.split(s):
            part = part.strip()
            if len(part) >= MIN_SENT_LEN:
                sents.append(part)
    return sents


def find_dups(text, threshold=SIM_THRESHOLD):
    """找出跨节重复句对，返回 [{a_sec, a, b_sec, b, sim}]。"""
    sections = split_sections(text)
    # 每节内的句子带去重（同一节重复写同一句也算问题，但先聚焦跨节）
    items = [(name, s) for name, body in sections for s in sentences_of(body)]
    dups = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            (sa, ta), (sb, tb) = items[i], items[j]
            if sa == sb:
                continue
            sim = similarity(ta, tb)
            if sim >= threshold:
                dups.append({"a_sec": sa, "a": ta, "b_sec": sb, "b": tb,
                             "sim": round(sim, 2)})
    # 同一句可能命中多句，按相似度降序，便于先看最像的
    dups.sort(key=lambda d: -d["sim"])
    return dups


def read_any(path: Path) -> str:
    """读成带 `## ` 标记的 markdown 文本。

    docx 不能直接拼 p.text：标题的层级信息在 style 里，纯文本会把「会议结论」
    「关键决策」这类节名与正文混成一片，split_sections 的 `^## ` 正则一条都匹配不上，
    结果永远报「未发现重复」（2026-12-05 实测：三节写同一句话却零报出）。
    这里按 Heading 样式还原 `#` 层级，Heading 1 → `## `（与纪要 md 的节级一致）。
    """
    if path.suffix.lower() == ".docx":
        from docx import Document
        doc = Document(str(path))
        out = []
        for p in doc.paragraphs:
            text = p.text.strip()
            if not text:
                continue
            style = (p.style.name or "")
            if style.startswith("Heading"):
                try:
                    level = int(style.split()[-1])
                except ValueError:
                    level = 2
                # docx 的 Heading 1 对应 md 的 ##（Title 才是 #）
                out.append("#" * (level + 1) + " " + text)
            else:
                out.append(text)
        return "\n".join(out)
    return path.read_text(encoding="utf-8")


def selftest():
    ok = fail = 0

    def check(name, cond, detail=""):
        nonlocal ok, fail
        if cond:
            ok += 1
            print(f"  PASS {name}")
        else:
            fail += 1
            print(f"  FAIL {name} {detail}")

    # 相似度：短句被长句包含应接近 1；不同事情应低分
    short = "决定成立绩效考核组，落在综合办公室"
    long = "会议决定成立绩效考核组，落在综合办公室，组长由该办公室负责人担任"
    other = "决定业务员提成按80%当年发放"
    check("短句被包含接近1", similarity(short, long) > 0.9, f"sim={similarity(short,long):.2f}")
    check("异事低分", similarity(short, other) < 0.3, f"sim={similarity(short,other):.2f}")
    check("空串不崩", similarity("", short) == 0.0)
    # 同义改写不该被抓——换了主谓的句子读起来不算重复
    rewrite = "决定设立绩效考核组，放在综合办公室"
    check("同义改写不判重复", similarity(short, rewrite) < SIM_THRESHOLD,
          f"sim={similarity(short,rewrite):.2f}")

    # 短句过滤：过渡语不参与比对
    body_short = "会议明确如下"
    check("短句被滤掉", sentences_of(body_short) == [])

    # 真重复应被抓：决策与内容写同一句
    text_dup = (
        "# 纪要\n\n## 关键决策\n\n"
        "**决定成立绩效考核组，落在综合办公室，由负责人担任组长。**\n\n"
        "## 会议内容\n\n"
        "会议决定成立绩效考核组，落在综合办公室，由负责人担任组长。\n"
    )
    dups = find_dups(text_dup)
    check("精确定位跨节重复", [(d["a_sec"], d["b_sec"]) for d in dups] == [("关键决策", "会议内容")], dups)

    # 各写一件事不应误报
    text_ok = (
        "# 纪要\n\n## 关键决策\n\n"
        "**决定成立绩效考核组，落在综合办公室，由负责人担任组长。**\n\n"
        "## 会议内容\n\n"
        "现行薪酬由固定工资、绩效工资、提成工资与分红等部分组成，其中固定工资含三块。\n"
    )
    check("不同内容不误报", find_dups(text_ok) == [], f"{find_dups(text_ok)}")

    # 同一节内重复不算跨节重复（本节内自查另说）
    text_same_sec = (
        "# 纪要\n\n## 关键决策\n\n"
        "**决定成立绩效考核组，落在综合办公室，由负责人担任组长。**\n\n"
        "**决定成立绩效考核组，落在综合办公室，由负责人担任组长。**\n"
    )
    check("同节内不计跨节", find_dups(text_same_sec) == [])

    # docx 路径：标题层级必须还原成 ## 标记，否则切不出节、永远零报
    try:
        from docx import Document
    except ModuleNotFoundError as exc:
        if exc.name != "docx":
            raise
        print("  SKIP python-docx 未安装")
    else:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.docx"
            doc = Document()
            for name in ("会议结论", "关键决策", "会议内容"):
                doc.add_heading(name, 1)
                doc.add_paragraph("决定成立绩效考核组，落在综合办公室，由负责人担任组长。")
            doc.save(str(p))
            got = read_any(p)
            check("docx 还原 ## 标记", "## 会议结论" in got, got[:80])
            check("docx 能切出节", len(split_sections(got)) == 3, str(len(split_sections(got))))
            pairs = [(d["a_sec"], d["b_sec"]) for d in find_dups(got)]
            check("docx 三节两两重复", sorted(pairs) == sorted([
                ("会议结论", "关键决策"), ("会议结论", "会议内容"), ("关键决策", "会议内容")]), pairs)

    print(f"\n合计：PASS {ok} / FAIL {fail}")
    return 0 if fail == 0 else 1


def main():
    ap = argparse.ArgumentParser(description="纪要跨节重复检测（一次会议只讲一次）")
    ap.add_argument("src", nargs="?", help="纪要 .md / .docx")
    ap.add_argument("--strict", action="store_true", help="检出重复即退出码 1")
    ap.add_argument("--json", default=None, help="把结果写成 JSON")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(selftest())
    if not args.src:
        ap.error("需要输入文件（或加 --selftest）")

    src = Path(args.src)
    if not src.is_file():
        sys.exit(f"输入不存在：{src}")

    dups = find_dups(read_any(src))
    if not dups:
        print("[重复检测] 未发现跨节重复")
        sys.exit(0)

    print(f"[重复检测] 发现 {len(dups)} 组跨节重复：")
    for d in dups:
        print(f"  {d['sim']}  {d['a_sec']}：{d['a'][:40]}")
        print(f"        {d['b_sec']}：{d['b'][:40]}")
    print("\n建议：保留在更靠前的一节（结论/决策优先），另一节删掉或改为指向。")
    sys.exit(1 if args.strict else 0)


if __name__ == "__main__":
    main()
