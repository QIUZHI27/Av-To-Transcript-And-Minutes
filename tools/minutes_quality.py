#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""minutes_quality.py — 纪要结构化导出与质量校验的统一入口。

管线只负责产出会议原文，纪要是会话内 AI 按 meeting-notes-expert 模板写的。
因此这里不生成纪要，只做两件下游需要的事：

  1. 导出：把纪要 md/docx 解析成结构化 JSON（基本信息/各节/行动项表/决策列表），
     供任务同步与跨会议检索使用。新纪要从六列待办事项表提取责任人和协办人，
     无待办任务时返回空数组。
  2. 校验：跑 meeting-notes-expert 自带的校验器，把 FAIL/WARN 转成机器可读结论。

两条实现都复用技能里的 `validate_minutes.py`，不另写解析器——两套解析必然漂移。

跑法：
  python tools/minutes_quality.py --export <纪要.md|docx> [--out <json>] [--source <原文.md>]
  python tools/minutes_quality.py --check  <纪要.md|docx> [--source <原文.md>]
  python tools/minutes_quality.py --export <纪要> --check     # 两者一起做
  python tools/minutes_quality.py --selftest
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent

# 技能是独立仓库（github.com/QIUZHI27/meeting-notes-expert），本仓不携带副本。
# 定位顺序：环境变量 → 用户级安装目录。找不到时由调用方降级，不报错中断。
# 2026-11-22 前这里还有一层「本仓 skills/ 副本」兜底，副本删除后该分支已无意义，一并去掉。


def _skill_dir() -> Path | None:
    """定位 meeting-notes-expert 技能目录；找不到返回 None。"""
    import os
    env = os.environ.get("MEETING_SKILL_DIR")
    home = Path.home()
    cands = ([Path(env)] if env else []) + [
        home / ".codex/skills/meeting-notes-expert",
        home / ".agents/skills/meeting-notes-expert",
        home / ".claude/skills/meeting-notes-expert",
    ]
    for c in cands:
        if (c / "scripts/validate_minutes.py").is_file():
            return c
    return None


def _load_validator():
    """按路径加载 validate_minutes 模块，避免依赖 sys.path 顺序。"""
    skill = _skill_dir()
    if skill is None:
        raise FileNotFoundError(
            "找不到 meeting-notes-expert 技能（需要其 scripts/validate_minutes.py）；"
            "可用 MEETING_SKILL_DIR 指定")
    path = skill / "scripts/validate_minutes.py"
    spec = importlib.util.spec_from_file_location("validate_minutes", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_source_text(source: Path | None) -> str | None:
    """复用技能的格式分流与编码探测，禁止将压缩的 Word 文档按文本解码。"""
    if source is None:
        return None
    path = Path(source)
    mod = _load_validator()
    if hasattr(mod, "read_source_text"):
        text = mod.read_source_text(path)
    elif path.suffix.lower() in (".txt", ".md"):
        text = path.read_text(encoding="utf-8-sig")
    else:
        raise ValueError("当前纪要技能不支持此原文格式，请更新 meeting-notes-expert")
    if not text or not text.strip():
        raise ValueError(f"未读到原文正文：{path.name}")
    return text


def export(path: Path, out: Path | None = None, source: Path | None = None) -> dict:
    """导出结构化纪要；默认写同目录 `<stem>.json`。

    返回统计与 JSON 内容，但调用方打印时只取 json/action_items/decisions 三个计数，
    不要把 data 整体串进日志——整份行动项与决策会把一行日志撑成几百字（实测）。
    """
    mod = _load_validator()
    data = (mod.export_structured(Path(path), source_text=read_source_text(source))
            if source else mod.export_structured(Path(path)))
    target = Path(out) if out else Path(path).with_suffix(".json")
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"json": str(target),
            "action_items": len(data.get("action_items") or []),
            "decisions": len(data.get("decisions") or []),
            "data": data}


def check(path: Path, source: Path | None = None, strict: bool = False) -> dict:
    """跑校验，返回 {status, fails, warns, results}。

    不抛异常也不以非零退出表达「纪要有问题」：纪要是人写的稿子，
    校验结论是给它看的元信息，不是让管线判死的开关。
    """
    mod = _load_validator()
    rc, results = mod.validate(Path(path), read_source_text(source), strict)
    status, warnings = mod.summarize(results)
    fails = [{"step": r[1], "detail": r[2]} for r in results if r[0] == "FAIL"]
    warns = [{"step": r[1], "detail": r[2]} for r in results if r[0] == "WARN"]
    return {"status": status, "rc": rc, "fails": fails, "warns": warns,
            "results": [[r[0], r[1], r[2]] for r in results]}


def _print_check(res: dict, name: str) -> None:
    total = len(res["results"])
    passed = sum(1 for r in res["results"] if r[0] == "PASS")
    print(f"[校验] {name}：{res['status']}（PASS {passed}/{total}）")
    for item in res["fails"]:
        print(f"  FAIL {item['step']}  {item['detail']}", file=sys.stderr)
    for item in res["warns"]:
        print(f"  WARN {item['step']}  {item['detail']}", file=sys.stderr)


def selftest() -> int:
    """自检：技能可定位、校验器可加载、导出结构含必备键。

    技能是独立仓库，本仓不携带副本——「技能未安装」是合法部署形态（CI 就是这种），
    此时依赖技能的断言无从验证，跳过并说明，不判失败。判失败的只有「找到了技能
    但功能不对」这一类，那才是真缺陷。
    """
    fails = []

    def ck(name, cond, detail=""):
        print(f"  {'PASS' if cond else 'FAIL'} {name}" + (f"  {detail}" if not cond else ""))
        if not cond:
            fails.append(name)

    skill = _skill_dir()
    if skill is None:
        print("SELFTEST SKIP（未安装独立纪要技能，未运行校验和导出断言）")
        return 0
    ck("能定位 meeting-notes-expert", skill is not None)
    mod = _load_validator()
    ck("校验器可加载", hasattr(mod, "validate") and hasattr(mod, "export_structured"))

    # 端到端自检：临时生成一份最小纪要，验证导出键齐全与三态返回。
    # 不依赖仓库内的固定样例文件，自检在任何检出状态下都能跑。
    import tempfile
    sample = (
        "# 会议纪要：自检样例\n\n"
        "## 会议基本信息\n\n会议主题：自检\n会议时间：2026-11-18\n\n"
        "## 会议结论\n\n本次决定采用方案 A。\n\n"
        "## 关键决策\n\n1. 决定采用方案 A。\n\n"
        "## 待办事项\n\n"
        "| 序号 | 待办事项 | 责任人/责任部门 | 完成时间 | 优先级 | 状态 | 备注 |\n"
        "|---|---|---|---|---|---|---|\n"
        "| 1 | 完成自检 | 张三 | 待定 | 中 | 未开始 | 优先级未明示；出处：00:10 张三 |\n\n"
        "## 会议内容\n\n### 议题\n\n确定采用方案 A。\n"
    )
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "selfcheck.md"
        src.write_text(sample, encoding="utf-8")
        out = Path(td) / "x.json"
        data = export(src, out)
        ck("落盘内容与导出数据一致", out.is_file() and json.loads(out.read_text(encoding="utf-8")) == data["data"])
        for k in ("basic_info", "sections", "action_items", "decisions"):
            ck(f"导出含 {k}", bool(data["data"].get(k)))
        ck("任务和责任人准确", [(a["task"], a["owner"]) for a in data["data"]["action_items"]]
           == [("完成自检", "张三")])
        ck("决策内容准确", [d["text"] for d in data["data"]["decisions"]] == ["决定采用方案 A。"])
        res = check(src)
        ck("有效样稿通过校验", res["rc"] == 0 and res["status"] in ("complete", "degraded")
           and not res["fails"] and bool(res["results"]), res["status"])
        src.write_text(sample.replace("2026-11-18", "待确认"), encoding="utf-8")
        bad = check(src)
        ck("禁用标注触发校验失败", bad["rc"] != 0 and bad["status"] == "failed"
           and any("禁用标注" in f.get("step", "") for f in bad["fails"]), bad["status"])

    print("SELFTEST", "PASS" if not fails else f"FAIL（{len(fails)} 项）")
    return 0 if not fails else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="纪要结构化导出与质量校验")
    ap.add_argument("file", nargs="?", help="纪要 md/docx")
    ap.add_argument("--export", action="store_true", help="导出结构化 JSON")
    ap.add_argument("--check", action="store_true", help="跑质量校验")
    ap.add_argument("--out", default=None, help="导出 JSON 路径（默认同目录 <stem>.json）")
    ap.add_argument("--source", type=Path, help="会议原文（Word 或 Markdown），用于数字与责任人溯源")
    ap.add_argument("--strict", action="store_true", help="WARN 也判失败")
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
    if not ns.export and not ns.check:
        ns.export = ns.check = True

    if ns.export:
        try:
            data = export(path, Path(ns.out) if ns.out else None, ns.source)
        except Exception as e:
            print(f"[导出] 失败：{e}", file=sys.stderr)
            return 1
        print(f"[导出] {data['json']}（行动项 {data['action_items']} 条，"
              f"决策 {data['decisions']} 条）")
    if ns.check:
        try:
            res = check(path, ns.source, ns.strict)
        except (OSError, ValueError) as exc:
            print(f"[校验] 失败：{exc}", file=sys.stderr)
            return 1
        _print_check(res, path.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
