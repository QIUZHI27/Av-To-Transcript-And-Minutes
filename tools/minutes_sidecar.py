#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""minutes_sidecar.py — 纪要旁挂处理：发现 → 校验 → 查重 → 清洗。

为什么要单独一个模块：这四步是「转写跑完之后，对同目录纪要做的收尾处理」，
与转写本身无关，且每一步都只是调用 tools/ 下的独立脚本。放在 2400 行的主管线里
既不好单独测试，也让加新检查项时继续膨胀主文件。

设计约束：本模块**不 import 主管线**。三样外部依赖由调用方注入——
  tools_dir    tools/ 目录（定位 minutes_quality / check_minutes_dup / strip_minutes_sources）
  env_factory()  子进程环境 dict（主管线要锁 UTF-8）
  python_exe   跑子脚本的解释器（默认当前 sys.executable）

处理链的固定顺序（顺序有语义，不能调换）：
  1. 校验与导出 JSON  —— 发现纪要就做，产出结构化旁挂
  2. 跨节重复自检     —— 必须在清洗之前：出处锚点还在时句子更长，containment 更稳
  3. 交付稿清洗       —— 剥离出处、检出长引文，只作用于 docx

全程只告警不抛错：纪要是人写的稿子，任何一步失败都不该让转写结果被判失败，
更不该阻断批量里其余素材。
"""
import subprocess
import sys
from pathlib import Path


def find_minutes(stem_dir, media_dir, out_stem):
    """定位纪要文件：先工作子目录，再素材所在目录。

    meeting-notes-expert v1.23.0 起纪要固定交付到录音目录，所以非 flat 模式也必须查
    media_dir——只看工作子目录会让新落点下的纪要永远发现不了。

    纪要名有两种口径（2026-12-07 起）：主题模式「纪要-<主题>-<日期>」，历史
    「会议纪要-<录音名>」。不用「去掉 out_stem 第一个 - 前缀」反推——主题名可能自带
    横线，切出来的 stem 与录音名对不上，纪要就永远发现不了。改为按目录扫候选名，
    主题名精确匹配优先，其次任何「纪要-*.docx」（同一目录通常只有一个待处理会议）。
    """
    dirs = [stem_dir]
    if media_dir is not None and media_dir != stem_dir:
        dirs.append(media_dir)
    stem = out_stem.split("-", 1)[-1]
    # 「原文-<主题>-<日期>」→ 主题 = 去掉「原文-」前缀与末尾「-<8位日期>」
    theme = None
    if out_stem.startswith("原文-"):
        rest = out_stem[len("原文-"):]
        parts = rest.rsplit("-", 1)
        if len(parts) == 2 and parts[1].isdigit():
            theme = parts[0]
    for d in dirs:
        if theme:
            for ext in (".md", ".docx"):
                p = d / f"纪要-{theme}{ext}"
                if p.is_file():
                    return p
        for ext in (".md", ".docx"):
            p = d / f"会议纪要-{stem}{ext}"
            if p.is_file():
                return p
        # 兜底：目录里任意「纪要-*.docx/md」，同一目录通常只有一个待处理会议
        for ext in (".docx", ".md"):
            hits = sorted(d.glob(f"纪要-*{ext}"))
            if hits:
                return hits[0]
    return None


class MinutesSidecar:
    """纪要收尾处理器。实例持有注入的依赖，方法各管一步。"""

    def __init__(self, tools_dir, env_factory=None, python_exe=None):
        self.tools_dir = Path(tools_dir)
        self._env_factory = env_factory or (lambda: None)
        self.python_exe = python_exe or sys.executable

    def _run(self, argv):
        """跑一个 tools 子脚本，返回 CompletedProcess。异常由调用方处理。"""
        return subprocess.run([self.python_exe, *map(str, argv)],
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace", check=False,
                              env=self._env_factory(), shell=False)

    # ---- 1. 校验与导出 ----
    def check_and_export(self, minutes, stem_dir, out_stem, source_md):
        """结构化 JSON 导出 + 质量校验。

        触发条件是「同目录存在纪要」，不是「本次转写成功」，因为纪要往往在转写之后
        由会话内 AI 写出——管线重跑一次就会自动补上 JSON，不需要另外手工跑命令。

        JSON 落工作子目录而不是纪要旁边：交付规则要求录音目录只多出纪要 docx 一件，
        把 json 也放过去会破坏这条；代价是 flat 删工作目录时 json 一并消失，
        此时纪要 docx 仍在录音目录。
        """
        tool = self.tools_dir / "minutes_quality.py"
        if not tool.is_file():
            return False
        stem = out_stem.split("-", 1)[-1]
        out_json = stem_dir / f"会议纪要-{stem}.json"
        try:
            proc = self._run([tool, minutes, "--export", "--check",
                              "--out", out_json, "--source", source_md])
        except OSError:
            print(f"[提示] {minutes.name}：纪要导出或校验未完成，已保留原始稿"
                  f"（转写结果不受影响）", file=sys.stderr)
            return False
        # 校验结论要让人在主管线日志里看到：这一步的价值就是「格式问题在交付前暴露」，
        # 静默跑完等于没跑。
        for line in ((proc.stdout or "") + (proc.stderr or "")).strip().splitlines():
            if line.startswith(("[导出]", "[校验]", "  FAIL", "  WARN")):
                print(f"[纪要] {line.strip()}")
        return True

    # ---- 2. 跨节重复自检 ----
    def check_dup(self, minutes):
        """同一件事在几节各写一遍是最高频的返工原因。

        只告警不阻断：重复属于文体问题，不影响可用性，但它必须被看见——
        实测首版 4300 字与去重后 1943 字信息量相同，读者多读的那一半全是重复。

        必须在清洗之前：出处锚点还没剥离时句子更长，containment 更稳。
        """
        tool = self.tools_dir / "check_minutes_dup.py"
        if not tool.is_file():
            return
        try:
            proc = self._run([tool, minutes])
        except OSError as exc:
            print(f"[提示] {minutes.name}：重复检测未执行（{type(exc).__name__}）",
                  file=sys.stderr)
            return
        for line in ((proc.stdout or "") + (proc.stderr or "")).strip().splitlines():
            if line.strip():
                print(f"[纪要去重] {line.strip()}")

    # ---- 3. 交付稿清洗 ----
    def clean(self, minutes):
        """剥离出处标注，并提醒改写逐字原话。

        为什么挂在管线里而不是留给人工：出处与整句口语原话都是「校验需要、交付不要」
        的东西，靠每次记得手工跑一步必然漏（2026-12-05 实测漏了两轮才被用户指出）。

        只对 docx 生效，且只就地改那一份：工作子目录里的 md 稿要喂给校验器，
        剥了出处会让溯源全部失效。
        """
        if minutes.suffix.lower() != ".docx":
            return
        tool = self.tools_dir / "strip_minutes_sources.py"
        if not tool.is_file():
            return
        try:
            proc = self._run([tool, minutes, "--quiet"])
        except OSError as exc:
            print(f"[提示] {minutes.name}：交付稿清洗未完成（{type(exc).__name__}），"
                  f"纪要仍可用", file=sys.stderr)
            return
        for line in ((proc.stdout or "") + (proc.stderr or "")).strip().splitlines():
            if line.strip():
                print(f"[纪要清洗] {line.strip()}")
        if proc.returncode != 0:
            print(f"[纪要清洗] {minutes.name} 仍需人工处理（见上），"
                  f"交付前请改写后再跑一次", file=sys.stderr)

    # ---- 总入口 ----
    def handle(self, stem_dir, media_dir, out_stem, source_md):
        """按固定顺序跑完三步。顺序有语义，不能调换（见模块 docstring）。"""
        minutes = find_minutes(stem_dir, media_dir, out_stem)
        if minutes is None:
            return
        self.check_and_export(minutes, stem_dir, out_stem, source_md)
        self.check_dup(minutes)
        self.clean(minutes)
