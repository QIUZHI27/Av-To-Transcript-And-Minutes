#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_shared_rules.py — 两仓 AGENTS.md 共享规则段一致性机检。

为什么需要它：`av-to-transcript-and-minutes` 与 `meeting-notes-expert` 是两个仓库，
但「PR 流程 / 提交门禁 / 版本记录 / 副本同步」这套规则对两边都成立。分开写两份
必然漂移——同一件事在两仓各写一套的后果实测过：技能仓要求「version 与 CHANGELOG
首条一致」，本仓连 CHANGELOG 都没有；技能仓写「合并后手工删分支」，本仓压根没写
PR 流程，结果每次都凭记忆走。

做法：共享段用 HTML 注释标记包裹，标记之间的内容必须**逐字一致**
（`<!-- SHARED-RULES:BEGIN -->` … `<!-- SHARED-RULES:END -->`）。
技能仓是规则的权威源，本仓的共享段由本脚本从技能仓复制。

跑法：
  python scripts/check_shared_rules.py                    # 只比对，不一致退出码 1
  python scripts/check_shared_rules.py --fix              # 用技能仓版覆盖本仓共享段
  python scripts/check_shared_rules.py --selftest         # 零依赖自检

技能仓不存在时（CI 里不 clone 两仓）按 SKIP 处理并退出码 0，与
`check_skill_sync.py` 的降级口径一致——不能因为拿不到权威源就判失败。
"""
import argparse
import re
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

BEGIN = "<!-- SHARED-RULES:BEGIN -->"
END = "<!-- SHARED-RULES:END -->"
# 共享段在两个 AGENTS.md 里的位置锚点：插在「通用规则见全局」之后、仓特有内容之前。
ANCHOR_AFTER = "通用规则见全局 `~/.codex/AGENTS.md`。"


def extract_shared(text):
    """取出共享段正文（不含标记行本身）；没有标记返回 None。"""
    b = text.find(BEGIN)
    e = text.find(END)
    if b < 0 or e < 0 or e < b:
        return None
    return text[b + len(BEGIN):e]


def replace_shared(text, body):
    """用 body 替换文本里的共享段；没有标记时插到锚点段之后。返回新文本。"""
    b = text.find(BEGIN)
    e = text.find(END)
    block = BEGIN + body + END
    if b >= 0 and e > b:
        return text[:b] + block + text[e + len(END):]
    # 没有标记：插在锚点段落之后
    idx = text.find(ANCHOR_AFTER)
    if idx < 0:
        return None
    line_end = text.find("\n", idx)
    if line_end < 0:
        line_end = len(text)
    return text[:line_end + 1] + "\n" + block + "\n" + text[line_end + 1:]


def normalize(body):
    """比对口径：统一换行、去行尾空白、首尾各留一个换行。"""
    if body is None:
        return None
    lines = [ln.rstrip() for ln in body.replace("\r\n", "\n").split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n" + "\n".join(lines) + "\n"


def selftest():
    ok = fail = 0

    def check(name, cond, detail=""):
        nonlocal ok, fail
        if cond:
            ok += 1
            print(f"[PASS] {name}")
        else:
            fail += 1
            print(f"[FAIL] {name}" + (f"  {detail}" if detail else ""))

    doc = "# 规则\n\n通用规则见全局 `~/.codex/AGENTS.md`。\n\n## 仓特有\n\n内容。\n"
    body = "\n## 共享\n\n内容。\n"
    filled = replace_shared(doc, body)
    check("无标记时能插入", filled is not None and BEGIN in filled and END in filled)
    check("插入位置在锚点之后",
          filled.index(ANCHOR_AFTER) < filled.index(BEGIN),
          filled)
    check("仓特有内容保留", "## 仓特有" in filled)

    check("能取出共享段", normalize(extract_shared(filled)) == normalize(body),
          repr(normalize(extract_shared(filled))))

    replaced = replace_shared(filled, "\n## 共享\n\n改了。\n")
    check("替换幂等不重复插入", replaced.count(BEGIN) == 1, replaced)
    check("替换后内容更新", "改了。" in replaced)
    check("替换后仓特有内容仍在", "## 仓特有" in replaced)

    check("CRLF 视为相同",
          normalize("\r\n## 共享\r\n\r\n内容。\r\n") == normalize(body))
    check("行尾空白视为相同",
          normalize("\n## 共享   \n\n内容。\n") == normalize(body))
    check("缺失标记返回 None", extract_shared("# 无标记\n") is None)
    check("锚点缺失时插入返回 None",
          replace_shared("# 没有锚点\n", body) is None)

    # 直接走命令入口，验证空源不能覆盖现有规则，修复后必须重新读回比对。
    from contextlib import redirect_stderr, redirect_stdout
    from io import StringIO
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src, dst = root / "upstream" / "AGENTS.md", root / "repo" / "AGENTS.md"
        src.parent.mkdir()
        dst.parent.mkdir()
        dst.write_text(filled, encoding="utf-8")
        argv = ["--repo-root", str(dst.parent), "--upstream-root", str(src.parent)]

        def run(*extra):
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                return main(argv + list(extra))

        for name, text in (("缺标记", doc), ("共享段为空", BEGIN + " \n " + END)):
            src.write_text(text, encoding="utf-8")
            check(f"源{name}时拒绝比对和覆盖", run() == run("--fix") == 2 and
                  dst.read_text(encoding="utf-8") == filled)
        src.write_text(replaced, encoding="utf-8")
        check("发现真实差异", run() == 1)
        check("修复后读回一致", run("--fix") == 0 and dst.read_text(encoding="utf-8") == replaced
              and run() == 0)

    print(f"\n合计：PASS {ok} / FAIL {fail}")
    return 0 if fail == 0 else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="两仓 AGENTS.md 共享规则段一致性检查")
    ap.add_argument("--repo-root", default=None, help="本仓根（默认脚本上两级）")
    ap.add_argument("--upstream-root", default=None,
                    help="技能仓根（默认本仓同级同名目录，不存在则 SKIP）")
    ap.add_argument("--skill", default="meeting-notes-expert")
    ap.add_argument("--fix", action="store_true", help="用技能仓版覆盖本仓共享段")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()

    repo_root = Path(args.repo_root) if args.repo_root else REPO_ROOT
    up_root = (Path(args.upstream_root) if args.upstream_root
               else repo_root.parent / args.skill)
    src_file = up_root / "AGENTS.md"
    dst_file = repo_root / "AGENTS.md"
    if not src_file.is_file():
        print(f"SKIP 技能仓 AGENTS.md 不存在：{src_file}")
        print("（两仓未同目录 clone 时本检查不适用，与 check_skill_sync 同口径）")
        return 0
    if not dst_file.is_file():
        print(f"本仓 AGENTS.md 不存在：{dst_file}", file=sys.stderr)
        return 2

    src_body = normalize(extract_shared(src_file.read_text(encoding="utf-8")))
    if not src_body or not src_body.strip():
        # 规则 11 的零命中断言：权威源里没有共享段时报「规则失效」，不能静默全绿
        print(f"规则失效：技能仓 AGENTS.md 里没有非空的共享段标记（{BEGIN} … {END}）",
              file=sys.stderr)
        return 2

    dst_text = dst_file.read_text(encoding="utf-8")
    dst_body = normalize(extract_shared(dst_text))
    if dst_body == src_body:
        print(f"共享规则段一致（{len(src_body.splitlines())} 行）")
        return 0

    if args.fix:
        new_text = replace_shared(dst_text, src_body)
        if new_text is None:
            print(f"无法写入：本仓 AGENTS.md 缺少锚点「{ANCHOR_AFTER}」", file=sys.stderr)
            return 2
        dst_file.write_text(new_text, encoding="utf-8")
        print(f"已用技能仓版覆盖本仓共享段：{dst_file}")
        return 0

    if dst_body is None:
        print("共享规则段缺失：本仓 AGENTS.md 里没有 SHARED-RULES 标记", file=sys.stderr)
    else:
        # 逐行给出第一处差异，便于定位
        src_lines = src_body.strip().split("\n")
        dst_lines = dst_body.strip().split("\n")
        for i in range(max(len(src_lines), len(dst_lines))):
            s = src_lines[i] if i < len(src_lines) else "<缺行>"
            d = dst_lines[i] if i < len(dst_lines) else "<缺行>"
            if s != d:
                print(f"第一处差异在第 {i + 1} 行：", file=sys.stderr)
                print(f"  技能仓：{s}", file=sys.stderr)
                print(f"  本仓  ：{d}", file=sys.stderr)
                break
    print("结论：共享规则段不一致，跑 --fix 用技能仓版覆盖", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
