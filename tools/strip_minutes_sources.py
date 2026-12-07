#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""strip_minutes_sources.py — 纪要交付前清洗：剥离出处标注 + 检出逐字原话。

为什么需要这一层：`meeting-notes-expert` 技能要求待办备注写「出处：00:35 张三」、
决策条目可带「（出处：…）」锚点，正文里还鼓励留逐字引文作为「确实读过会」的证据。
这些对校验有用，但交付给读者的成果稿不需要——时间戳对不读原文的人毫无意义，
逐字原话读起来是口语碎句。两个需求方向相反，所以分两次落盘：

    md 稿（带出处与引文） → 校验 → docx → 清洗 → 交付稿

清洗分两类动作，性质不同：

  自动剥离（确定、无歧义，直接改）
    决策段落  句末的「（出处：1:09:10「…」）」整段删除
    待办备注  「出处：1:09:10 说话人1；」前缀删除，保留其后的说明文字

  只报不改（需要语义判断，交给写稿人）
    长逐字引文  长度 ≥ MIN_QUOTE_LEN 的「…」——把口语原话改写成书面总结，
                属于改写而非删标点，脚本无法保证不歪曲原意，故只告警。
                术语强调（「绩效」「绩效奖金」这类短词）不受影响。

剥离只动「出处」这一种标注，不改任何事实表述、不动加粗与表格版式，
所以剥离后的事实内容与校验通过的那一版逐字一致。

跑法：
  python tools/strip_minutes_sources.py <纪要.docx|md>            # 就地剥离
  python tools/strip_minutes_sources.py <in.docx> <out.docx>      # 另存
  python tools/strip_minutes_sources.py <纪要.docx> --check       # 只报告，不写
  python tools/strip_minutes_sources.py --selftest
"""
import argparse
import re
import sys
from pathlib import Path

# 决策段落末尾的锚点。与技能 validate_minutes.py 的 split_decision_source 同源口径：
# 括号可有可无，出处到句末为止。
DECISION_SOURCE_RE = re.compile(r"[（(]?\s*出处[：:][^）)]*[）)]?\s*$")

# 待办备注列里的前缀：「出处：…；」后面还接着说明，只删前缀不删说明。
# 匹配到第一个分号为界，因为备注固定写成「出处：<锚点>；<说明>」。
# 前导空白单独捕获再补回：单元格文本是 "| 出处：… |"，split 后带一个空格，
# 若连空格一起吃掉，表格竖线会贴住文字（实测输出 "|须填真实姓名"）。
NOTE_SOURCE_PREFIX_RE = re.compile(r"^(\s*)出处[：:][^；;]*[；;]\s*(?=\S)")

# 长逐字引文阈值：20 字以上基本只可能是成句的口语原话。
# 定这个数的依据：术语强调（「绩效」「绩效奖金」）都在 5 字以内，
# 短引文（「谁来考核、怎么考核」9 字）多为短语引用，删掉会伤语义；
# 20 字以上必定是整句，属于该被改写的对象。
MIN_QUOTE_LEN = 20
QUOTE_RE = re.compile(r"「([^」]{%d,})」" % MIN_QUOTE_LEN)


def strip_decision_text(text):
    """删掉决策句末的出处锚点，返回删后的文本。无锚点时原样返回。"""
    return DECISION_SOURCE_RE.sub("", text or "")


def strip_note_text(text):
    """删掉备注开头的「出处：…；」，保留其后的说明与前导空白。无前缀时原样返回。"""
    m = NOTE_SOURCE_PREFIX_RE.match(text or "")
    if not m:
        return text or ""
    return m.group(1) + (text or "")[m.end():]


def _has_source(text):
    return "出处" in (text or "")


def find_long_quotes(text):
    """找长度 ≥ MIN_QUOTE_LEN 的「…」，返回原文片段列表。

    只报不改：把口语原话改写成书面总结属于改写，脚本做不了——
    删掉引号会留下病句（「汇报指出，。」），机械替换又必然歪曲原意。
    这类必须由写稿人看着原文重述，所以脚本只负责让它无法被忽略。"""
    return [m.group(1) for m in QUOTE_RE.finditer(text or "")]


def strip_docx(src: Path, dst: Path) -> dict:
    """按 run 级替换处理 docx：保留段内局部加粗，不重建段落。

    为什么不用段落级重写：决策句的加粗只覆盖前半句（结论部分），
    整段重写会把后半句也变成加粗，版式随之走形。
    """
    from docx import Document

    doc = Document(str(src))
    n_dec = n_note = 0
    leftover, quotes = [], []

    for p in doc.paragraphs:
        quotes.extend(find_long_quotes(p.text))
        if not _has_source(p.text):
            continue
        if DECISION_SOURCE_RE.search(p.text):
            # 锚点落在最后一个 run：加粗 run 只含决策句本身，锚点在正文 run 里
            last = p.runs[-1] if p.runs else None
            if last is not None:
                new = strip_decision_text(last.text)
                if new != last.text:
                    last.text = new
                    n_dec += 1
        if _has_source(p.text):
            leftover.append(("段落", p.text[:60]))

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                quotes.extend(find_long_quotes(cell.text))
                if not _has_source(cell.text):
                    continue
                for p in cell.paragraphs:
                    for r in p.runs:
                        new = strip_note_text(r.text)
                        if new != r.text:
                            r.text = new
                            n_note += 1
                if _has_source(cell.text):
                    leftover.append(("单元格", cell.text[:60]))

    doc.save(str(dst))
    return {"decisions": n_dec, "notes": n_note,
            "leftover": leftover, "quotes": quotes}


def strip_md(src: Path, dst: Path) -> dict:
    """md 稿按行处理：表格行只动最后一个单元格，其余行整行去锚点。"""
    lines = src.read_text(encoding="utf-8").splitlines(keepends=True)
    out, n_dec, n_note, leftover, quotes = [], 0, 0, [], []

    for line in lines:
        body = line.rstrip("\n")
        newline = line[len(body):]
        quotes.extend(find_long_quotes(body))
        # 表格行：只改最后一个单元格（备注列固定在末位）。
        # "| a | b |" 分割后末尾是空串，末列在 parts[-2]，不是 parts[-1]。
        if body.lstrip().startswith("|") and body.count("|") >= 3:
            parts = body.split("|")
            last_idx = len(parts) - 2
            if _has_source(parts[last_idx]):
                stripped = strip_note_text(parts[last_idx])
                if stripped != parts[last_idx]:
                    parts[last_idx] = stripped
                    n_note += 1
                body = "|".join(parts)
        elif _has_source(body) and DECISION_SOURCE_RE.search(body):
            stripped = strip_decision_text(body)
            if stripped != body:
                body = stripped
                n_dec += 1
        if _has_source(body):
            leftover.append(("行", body[:60]))
        out.append(body + newline)

    dst.write_text("".join(out), encoding="utf-8")
    # 表格行的出处记在备注计数里；决策锚点只数正文段落
    return {"decisions": n_dec, "notes": n_note,
            "leftover": leftover, "quotes": quotes}


def strip_any(src: Path, dst: Path) -> dict:
    suffix = src.suffix.lower()
    if suffix == ".docx":
        return strip_docx(src, dst)
    if suffix in (".md", ".markdown", ".txt"):
        return strip_md(src, dst)
    raise ValueError(f"不支持的格式：{suffix}（只认 .docx / .md / .txt）")


def selftest() -> int:
    """自检：三种输入形态各断言具体输出值，不只看「跑通了」。"""
    ok = fail = 0

    def check(name, got, want):
        nonlocal ok, fail
        if got == want:
            ok += 1
            print(f"  PASS {name}")
        else:
            fail += 1
            print(f"  FAIL {name}\n    got={got!r}\n    want={want!r}")

    # 决策锚点：中文括号、英文括号、无括号三种写法都要剥掉
    check("中文括号锚点", strip_decision_text("决定采用方案 A。（出处：1:09:10「全员考核」）"),
          "决定采用方案 A。")
    check("英文括号锚点", strip_decision_text("决定采用方案 A。(出处：00:35 张三)"),
          "决定采用方案 A。")
    check("无括号锚点", strip_decision_text("决定采用方案 A。出处：00:35 张三"),
          "决定采用方案 A。")
    check("无锚点原样", strip_decision_text("决定采用方案 A。"), "决定采用方案 A。")
    check("空串不崩", strip_decision_text(""), "")

    # 备注前缀：只删到第一个分号，后面的说明必须留着
    check("备注前缀", strip_note_text("出处：1:49:30 说话人1；须填真实姓名"),
          "须填真实姓名")
    check("备注到第二个分号", strip_note_text("出处：55:24 说话人1；须合法、合理"),
          "须合法、合理")
    check("备注无已知前缀原样", strip_note_text("须填真实姓名"), "须填真实姓名")
    check("说明里的分号不误伤", strip_note_text("出处：00:35 张三；A；B"), "A；B")
    # 前导空格必须保留，否则表格里竖线会贴住文字
    check("备注前导空格保留", strip_note_text(" 出处：00:35 张三；说明"), " 说明")

    # 长引文检测：≥20 字的「」算逐字原话，短术语不算
    check("超长引文检出",
          find_long_quotes("汇报指出，「你这里边说是对的了，就是说这个是对的，这就是工资部分嘛」。"),
          ["你这里边说是对的了，就是说这个是对的，这就是工资部分嘛"])
    check("术语强调不误报", find_long_quotes("决定把「绩效」与「绩效奖金」两个概念分开。"), [])
    check("边界 19 字不报", find_long_quotes("「" + "字" * 19 + "」"), [])
    check("边界 20 字检出", find_long_quotes("「" + "字" * 20 + "」"), ["字" * 20])

    # 端到端：md 表格只动末列，说明保留
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "in.md"
        dst = Path(td) / "out.md"
        src.write_text(
            "## 关键决策\n\n"
            "**决定采用方案 A。** 说明文字。（出处：1:09:10「全员考核」）\n\n"
            # 待办表样例：历史稿形态（2026-12-07 起新稿无此节），清洗逻辑仍需兼容
            "## 待办事项\n\n"
            "| 序号 | 待办事项 | 责任人 | 完成时间 | 优先级 | 状态 | 备注 |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n"
            "| 1 | 交材料 | 张三 | 2026-12-10 | 高 | 未开始 | 出处：00:35 张三；周五前给 |\n",
            encoding="utf-8")
        res = strip_any(src, dst)
        text = dst.read_text(encoding="utf-8")
        check("端到端：决策锚点 1 处", res["decisions"], 1)
        check("端到端：备注前缀 1 处", res["notes"], 1)
        check("端到端：无出处残留", text.count("出处"), 0)
        check("端到端：说明保留", "周五前给" in text, True)
        check("端到端：结论保留", "决定采用方案 A。" in text, True)
        check("端到端：表格列数不变",
              text.splitlines()[-1].count("|"), 8)

    print(f"\n合计：PASS {ok} / FAIL {fail}")
    return 0 if fail == 0 else 1


def _report_quotes(quotes):
    """长引文报告。返回是否仍有残留，供退出码用。"""
    if not quotes:
        return False
    print(f"[待改写] 检出 {len(quotes)} 处逐字原话（≥{MIN_QUOTE_LEN} 字），"
          f"交付稿应改成书面总结：")
    for q in quotes[:5]:
        print(f"  「{q[:60]}{'…' if len(q) > 60 else ''}」")
    if len(quotes) > 5:
        print(f"  ……另 {len(quotes) - 5} 处")
    return True


def main():
    ap = argparse.ArgumentParser(
        description="纪要交付前清洗：剥离出处标注（自动）+ 检出逐字原话（只报不改）")
    ap.add_argument("src", nargs="?", help="输入纪要（.docx / .md / .txt）")
    ap.add_argument("dst", nargs="?", help="输出路径；省略则就地编辑")
    ap.add_argument("--check", action="store_true",
                    help="只报告不写文件；有出处残留或长引文时退出码 1")
    ap.add_argument("--quiet", action="store_true",
                    help="只输出最终一行结论（供管线调用时压缩日志）")
    ap.add_argument("--selftest", action="store_true", help="跑内建自检")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(selftest())
    if not args.src:
        ap.error("需要输入文件（或加 --selftest）")

    src = Path(args.src)
    if not src.is_file():
        sys.exit(f"输入不存在：{src}")
    dst = Path(args.dst) if args.dst else src

    if args.check:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            probe = Path(td) / src.name
            res = strip_any(src, probe)
        if not args.quiet:
            print(f"[检查] 决策锚点可删 {res['decisions']} 处，"
                  f"备注前缀可删 {res['notes']} 处")
            if res["leftover"]:
                print(f"[注意] 仍有 {len(res['leftover'])} 处含「出处」，"
                      f"可能不是标准格式：")
                for kind, snippet in res["leftover"][:5]:
                    print(f"  {kind}：{snippet}")
        has_quote = _report_quotes(res["quotes"]) if not args.quiet else bool(res["quotes"])
        if args.quiet:
            print(f"[检查] 出处残留 {len(res['leftover'])} 处，"
                  f"逐字原话 {len(res['quotes'])} 处")
        sys.exit(0 if not res["leftover"] and not has_quote else 1)

    res = strip_any(src, dst)
    where = "就地更新" if dst == src else f"已写出 {dst}"
    if not args.quiet:
        print(f"[完成] {where}：决策锚点 {res['decisions']} 处，"
              f"备注前缀 {res['notes']} 处")
    if res["leftover"]:
        print(f"[注意] 仍有 {len(res['leftover'])} 处含「出处」字样，"
              f"未匹配标准格式：")
        for kind, snippet in res["leftover"][:5]:
            print(f"  {kind}：{snippet}")
    has_quote = _report_quotes(res["quotes"])
    sys.exit(1 if (res["leftover"] or has_quote) else 0)


if __name__ == "__main__":
    main()
