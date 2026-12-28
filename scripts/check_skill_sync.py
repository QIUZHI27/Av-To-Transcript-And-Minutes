"""双副本同步校验：比对仓库内技能与用户级安装副本是否一致。

用途
    技能同时存在于仓库（随项目分发）与用户级目录（实际被加载），两处手工同步无机检，
    历史上出过用户级副本长期停在 v1.8.1 未被发现的事故。本脚本把「是否同步」变成一条命令。

跑法
    python scripts/check_skill_sync.py                    # 检查，不一致 exit 1
    python scripts/check_skill_sync.py --skill meeting-notes-expert
    python scripts/check_skill_sync.py --fix              # 把仓库版覆盖到用户级
    python scripts/check_skill_sync.py --verbose          # 列出每个文件的状态
    python scripts/check_skill_sync.py --selftest         # 零依赖自检（CI 用）

判据
    · 只比技能实际运行需要的文件：SKILL.md / CHANGELOG.md / references / scripts
    · 换行符归一后再比对（.ps1 在仓库是 CRLF、用户级曾被写成 LF，纯字节比对必然误报）
    · 用户级多出的 backups/ 与 *.bak* 不算差异——那是历史备份，不是生效文件
    · 版本号从 SKILL.md frontmatter 读，两边版本不同直接判失败（这是最直观的脱节信号）

注意
    本脚本依赖本机实际安装的技能，**不适合作 CI 门槛**。CI 只跑 --selftest 验证工具本身。

退出码
    0 一致 / 1 不一致 / 2 路径缺失等环境问题
"""

import argparse
import hashlib
import os
import re
import shutil
import sys
from pathlib import Path

# 技能运行时需要的文件；备份、缓存、pycache 不在其中
SKIP_DIRS = {"__pycache__", "backups", ".git"}
SKIP_SUFFIXES = (".bak", ".pyc")
SKIP_PATTERNS = (r"\.bak-", r"\.bak$")
# 仓库级配置与开发资料：独立仓库是技能自己的仓，本仓副本只是被嵌进别人的仓，
# 两者的 .gitignore/.gitattributes 本就该不同（副本的忽略规则由所在仓决定），不算漂移。
# AGENTS.md 同理——它是给改这个仓的人看的开发规则，技能使用者不需要，
# 装到 ~/.agents/skills 也不会被读取。README/CHANGELOG 仍参与比对，因为使用者会看。
REPO_CONFIG_FILES = {".gitignore", ".gitattributes", ".gitmodules", "AGENTS.md"}
# 整目录不参与技能分发比对：.github/ 是 CI 配置，只对仓库自身有意义
REPO_ONLY_DIRS = {".github"}


def iter_skill_files(root: Path):
    """产出技能生效文件的相对路径（posix 形式），跳过备份与缓存。"""
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if any(part in REPO_ONLY_DIRS for part in rel.parts[:-1]):
            continue          # 仓库专属目录（.github 等）不参与技能分发比对
        if p.suffix in SKIP_SUFFIXES:
            continue
        if p.name in REPO_CONFIG_FILES:
            continue
        if any(re.search(pat, p.name) for pat in SKIP_PATTERNS):
            continue
        yield rel.as_posix()


def norm_bytes(data: bytes) -> bytes:
    """换行归一后再比：CRLF→LF。Windows 交付物与仓库文件本就允许换行符不同。"""
    return data.replace(b"\r\n", b"\n")


def digest(path: Path) -> str:
    return hashlib.md5(norm_bytes(path.read_bytes())).hexdigest()


def ver_tuple(v: str) -> tuple:
    """版本号转可比较元组；非数字段忽略，空串返回 ()（不参与比较）。"""
    return tuple(int(x) for x in re.findall(r"\d+", v or ""))


def read_version(skill_dir: Path) -> str:
    """从 SKILL.md frontmatter 读 version，读不到返回空串（不拦，只提示）。"""
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.is_file():
        return ""
    try:
        head = skill_md.read_text(encoding="utf-8", errors="replace")[:1200]
    except OSError:
        return ""
    m = re.match(r"---\n(.*?)\n---", head, re.S)
    if not m:
        return ""
    vm = re.search(r'version:\s*"?([0-9][^"\n]*)"?', m.group(1))
    return vm.group(1).strip() if vm else ""


def compare(repo: Path, user: Path, verbose: bool):
    """返回 (missing_in_user, missing_in_repo, differing) 三个列表。"""
    repo_files = set(iter_skill_files(repo))
    user_files = set(iter_skill_files(user))
    missing_in_user = sorted(repo_files - user_files)
    missing_in_repo = sorted(user_files - repo_files)
    differing = []
    for rel in sorted(repo_files & user_files):
        if digest(repo / rel) != digest(user / rel):
            differing.append(rel)
    if verbose:
        for rel in sorted(repo_files):
            status = "OK" if rel not in differing and rel not in missing_in_user else "DIFF"
            print(f"  [{status}] {rel}")
    return missing_in_user, missing_in_repo, differing


def installed_skill(skill, home, override=None):
    """按运行时优先级选择已安装副本。显式路径错误时不能悄悄改写另一份。"""
    if override and skill == "meeting-notes-expert":
        return Path(override).expanduser()
    candidates = [home / base / "skills" / skill for base in
                  (".agents", ".claude")]
    return next((p for p in candidates if (p / "SKILL.md").is_file()), candidates[0])


def selftest() -> int:
    """零依赖自检：临时目录造两套技能，验证「一致/版本漂移/缺文件/换行差异」四种判定。

    CI 环境没有本机 ~/.agents/skills，只能靠这里验证判断逻辑本身。
    """
    import tempfile

    passed = failed = 0

    def check(name, cond, detail=""):
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"[PASS] {name}")
        else:
            failed += 1
            print(f"[FAIL] {name}" + (f"  <<{detail}>>" if detail else ""))

    def make_skill(root: Path, version="1.0.0", extra_file=True):
        d = root / "meeting-notes-expert"
        (d / "references").mkdir(parents=True, exist_ok=True)
        (d / "scripts").mkdir(parents=True, exist_ok=True)
        (d / "SKILL.md").write_text(
            f'---\nname: t\nmetadata:\n  version: "{version}"\n---\n# t\n', encoding="utf-8")
        (d / "CHANGELOG.md").write_text("# log\n", encoding="utf-8")
        if extra_file:
            (d / "references" / "templates.md").write_text("# 模板\n", encoding="utf-8")
        return d

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        repo_root, user_root = base / "repo", base / "user"
        (repo_root / "skills").mkdir(parents=True)
        make_skill(repo_root / "skills")
        make_skill(user_root)

        # 1. 一致 → 0
        name = "meeting-notes-expert"
        home = base / "home"
        agents = home / ".agents/skills" / name
        check("首次安装默认使用共享目录", installed_skill(name, home) == agents)
        make_skill(home / ".codex" / "skills")
        check("旧副本不参与同步", installed_skill(name, home) == agents)
        claude = make_skill(home / ".claude/skills")
        check("保留独立助手目录兼容性", installed_skill(name, home) == claude)
        make_skill(agents.parent)
        check("多份安装优先使用共享目录", installed_skill(name, home) == agents)
        custom = make_skill(base / "custom")
        check("环境路径优先", installed_skill(name, home, str(custom)) == custom)
        missing = base / "not-installed"
        check("显式路径不存在时不改写其他副本", installed_skill(name, home, str(missing)) == missing)
        argv = ["--repo-root", str(repo_root), "--user-root", str(user_root)]
        check("一致时应 exit 0", main(argv) == 0)

        # 2. 换行符不同 → 仍算一致（CRLF vs LF 是 Windows 交付物常态）
        p = user_root / "meeting-notes-expert" / "scripts" / "docx2pdf_wps.ps1"
        p.write_bytes(b"param()\r\nWrite-Output 1\r\n")
        p2 = repo_root / "skills" / "meeting-notes-expert" / "scripts" / "docx2pdf_wps.ps1"
        p2.write_bytes(b"param()\nWrite-Output 1\n")
        check("仅换行符不同不算漂移", main(argv) == 0)

        # 3. 版本号漂移 → 1
        (user_root / "meeting-notes-expert" / "SKILL.md").write_text(
            '---\nname: t\nmetadata:\n  version: "0.9.0"\n---\n# t\n', encoding="utf-8")
        check("版本号不同应 exit 1", main(argv) == 1)

        # 4. 内容漂移 → 1，且 --fix 后归零
        (user_root / "meeting-notes-expert" / "SKILL.md").write_text(
            '---\nname: t\nmetadata:\n  version: "1.0.0"\n---\n# 改过\n', encoding="utf-8")
        check("内容不同应 exit 1", main(argv) == 1)
        check("--fix 后读回内容一致", main(argv + ["--fix"]) == 0 and main(argv) == 0 and
              (user_root / name / "SKILL.md").read_bytes() == (repo_root / "skills" / name / "SKILL.md").read_bytes())

        # 5. 用户级缺文件 → 1
        missing = user_root / name / "references" / "templates.md"
        missing.unlink()
        check("缺文件应 exit 1", main(argv) == 1)
        check("--fix 能补齐缺文件", main(argv + ["--fix"]) == 0 and missing.is_file() and
              missing.read_bytes() == (repo_root / "skills" / name / "references" / missing.name).read_bytes())

        # 6. backups/ 与 *.bak 不算差异
        bd = user_root / "meeting-notes-expert" / "backups"
        bd.mkdir(exist_ok=True)
        (bd / "SKILL.v1.1.0.bak.md").write_text("old\n", encoding="utf-8")
        (user_root / "meeting-notes-expert" / "SKILL.md.bak-20261028").write_text("old\n", encoding="utf-8")
        check("仅多出备份文件不算漂移", main(argv) == 0)

        # 7. 路径不存在 → 2
        check("用户级目录不存在应 exit 2",
              main(["--repo-root", str(repo_root), "--user-root", str(base / "nope")]) == 2)

        # 8. 独立仓库作为权威源：它直接对用户级比对（本仓副本已删除，不再参与）
        # 注意先清空用户级——前面用例往里面塞过文件和备份，不清会被算成「用户级多出文件」
        user_skill = user_root / "meeting-notes-expert"
        if user_skill.exists():
            shutil.rmtree(user_skill)
        upstream_root = base / "upstream"
        up = make_skill(upstream_root)   # 返回的是 <upstream_root>/meeting-notes-expert
        shutil.copytree(up, user_skill)
        up_argv = ["--repo-root", str(repo_root), "--user-root", str(user_root),
                   "--upstream-root", str(up)]
        check("独立仓库与用户级一致时 exit 0", main(up_argv) == 0)
        (up / "SKILL.md").write_text(
            '---\nname: t\nmetadata:\n  version: "2.0.0"\n---\n# 技能自己演化了\n', encoding="utf-8")
        check("独立仓库版本领先应 exit 1", main(up_argv) == 1)

        # 9. 独立仓库的 .gitignore 不算技能内容差异（它不是技能运行时文件）
        (up / "SKILL.md").write_text(
            '---\nname: t\nmetadata:\n  version: "1.0.0"\n---\n# t\n', encoding="utf-8")
        (up / ".gitignore").write_text("*.pyc\n", encoding="utf-8")
        check("独立仓库的 .gitignore 不算漂移", main(up_argv) == 0)

        # 9b. 仓库专属基础设施不算技能内容差异
        # 2026-11-26 实测：独立仓库加了 .github/workflows/tests.yml 与 AGENTS.md 后，
        # 比对误报「用户级缺文件」，因为它们只对仓库有意义、装到 ~/.agents/skills 无用途。
        (up / ".github" / "workflows").mkdir(parents=True, exist_ok=True)
        (up / ".github" / "workflows" / "tests.yml").write_text("on: push\n", encoding="utf-8")
        (up / "AGENTS.md").write_text("# 开发规则\n", encoding="utf-8")
        check(".github 与 AGENTS.md 不算漂移", main(up_argv) == 0)

        # 10. 本仓无副本时，权威源正确回退到独立仓库（删副本后的主场景）
        clean_argv = ["--repo-root", str(base / "empty-repo"), "--user-root", str(user_root),
                      "--upstream-root", str(up)]
        check("本仓无副本仍能工作", main(clean_argv) == 0)

        check("源与安装路径相同时拒绝自比对", main(argv + ["--upstream-root", str(user_skill)]) == 2)
        (user_skill / "agents").mkdir()
        ui = user_skill / "agents/openai.yaml"
        ui.write_text("local", encoding="utf-8")
        check("安装独有的界面元数据不能被忽略", main(clean_argv) == 1)
        (up / "agents").mkdir()
        (up / "agents/openai.yaml").write_text("merged", encoding="utf-8")
        check("元数据按源同步且再次校验", main(clean_argv + ["--fix"]) == 0 and
              ui.read_text(encoding="utf-8") == "merged" and main(clean_argv) == 0)

        # 11. 用户级版本反超权威源时，--fix 必须拒绝（否则静默降级）
        # 2026-11-26 实测：本机独立仓库停在 v1.15.1、用户级已到 v1.17.1，
        # 若不拦，--fix 会把用户级三个版本的新改动全部覆盖回旧版。
        (user_skill / "SKILL.md").write_text(
            '---\nname: t\nmetadata:\n  version: "2.0.0"\n---\n# 用户级已更新\n', encoding="utf-8")
        user_before = (user_skill / "SKILL.md").read_text(encoding="utf-8")
        check("用户级领先时 --fix 应拒绝并 exit 1", main(clean_argv + ["--fix"]) == 1)
        check("拒绝后用户级文件未被改写",
              (user_skill / "SKILL.md").read_text(encoding="utf-8") == user_before)
        (user_skill / "SKILL.md").write_text(
            '---\nname: t\nmetadata:\n  version: "1.0.0"\n---\n# t\n', encoding="utf-8")

    print(f"\nSELFTEST {'PASS' if not failed else 'FAIL'}（{passed} 通过 / {failed} 失败）")
    return 0 if not failed else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="比对仓库技能与用户级副本是否同步")
    ap.add_argument("--skill", default="meeting-notes-expert", help="技能目录名")
    ap.add_argument("--repo-root", default=None, help="仓库根（默认脚本上两级）")
    ap.add_argument("--user-root", default=None,
                    help="用户级技能根，优先于 MEETING_SKILL_DIR 和用户目录探测")
    ap.add_argument("--upstream-root", default=None,
                    help="独立仓库的技能目录（默认仓库同级目录下的同名技能；不存在则跳过比对）")
    ap.add_argument("--fix", action="store_true", help="用仓库版覆盖用户级缺失/不同的文件")
    ap.add_argument("--verbose", action="store_true", help="逐文件列出状态")
    ap.add_argument("--selftest", action="store_true", help="零依赖自检（CI 用，不碰本机目录）")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()

    repo_root = Path(args.repo_root) if args.repo_root else Path(__file__).resolve().parent.parent
    repo = repo_root / "skills" / args.skill
    user = (Path(args.user_root) / args.skill if args.user_root else
            installed_skill(args.skill, Path.home(), os.getenv("MEETING_SKILL_DIR")))
    # 权威源：独立仓库优先；仓库副本已删除时就用独立仓库直接对用户级。
    up_arg = Path(args.upstream_root) if args.upstream_root else repo_root.parent / args.skill
    source = up_arg if (up_arg / "SKILL.md").is_file() else repo

    if not source.is_dir():
        print(f"找不到技能权威源：{up_arg}（独立仓库）与 {repo}（本仓副本）均不存在", file=sys.stderr)
        return 2
    if source.resolve() == user.resolve():
        print("源目录与安装目录相同，无法验证独立副本", file=sys.stderr)
        return 2
    if not user.is_dir() or (args.fix and not args.user_root and not (user / "SKILL.md").is_file()):
        print(f"用户级技能目录不存在：{user}", file=sys.stderr)
        print("请检查 --user-root 或 MEETING_SKILL_DIR", file=sys.stderr)
        return 2

    print(f"校验安装位置 {user}")
    using_upstream = source == up_arg
    tag = "独立仓库" if using_upstream else "本仓副本"
    rv, uv = read_version(source), read_version(user)
    print(f"{tag} v{rv or '?'}  →  用户级 v{uv or '?'}")

    # 2026-11-26 实测：独立仓库本机停在 v1.15.1 而用户级已到 v1.17.1，
    # 此时 --fix 会把用户级单向降级回旧版。版本反超一律拒绝覆盖。
    user_ahead = bool(ver_tuple(uv) and ver_tuple(rv) and ver_tuple(uv) > ver_tuple(rv))
    if args.fix and user_ahead:
        print(f"拒绝 --fix：用户级 v{uv} 比{tag} v{rv} 新，覆盖会丢失用户级改动。",
              file=sys.stderr)
        print(f"先把{tag}更新到同版本（git pull 或手工同步）再跑一次。", file=sys.stderr)
        return 1

    missing_in_user, missing_in_repo, differing = compare(source, user, args.verbose)

    if args.fix:
        fixed = 0
        for rel in missing_in_user + differing:
            dst = user / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / rel, dst)
            fixed += 1
        print(f"已用{tag}覆盖 {fixed} 个文件到用户级")
        # 覆盖后必须重新读版本号与文件状态——沿用 fix 之前的值会让刚修好的项继续报错（实测）
        uv = read_version(user)
        missing_in_user, missing_in_repo, differing = compare(source, user, False)

    problems = []
    if rv and uv and rv != uv:
        problems.append(f"版本号不同：{tag} v{rv} vs 用户级 v{uv}")
    if missing_in_user:
        problems.append("用户级缺文件：" + "、".join(missing_in_user))
    if differing:
        problems.append("内容不同：" + "、".join(differing))
    if missing_in_repo:
        # 用户级独有的生效文件也值得报——说明权威源漏了东西
        problems.append(f"{tag}缺文件（用户级有）：" + "、".join(missing_in_repo))

    # 若本次以独立仓库为权威源，且本仓还残留副本，一并核对两者是否一致
    if using_upstream and repo.is_dir() and repo.resolve() != up_arg.resolve():
        uv2 = read_version(repo)
        m2, _r2, d2 = compare(up_arg, repo, False)
        if uv2 and rv and uv2 != rv:
            problems.append(f"本仓残留副本 v{uv2} 与独立仓库 v{rv} 版本不同")
        if m2:
            problems.append("本仓副本缺文件（独立仓库有）：" + "、".join(m2))
        if d2:
            problems.append("本仓副本与独立仓库内容不同：" + "、".join(d2))
        print(f"（另核对了本仓残留副本 v{uv2 or '?'}）")

    if problems:
        for p in problems:
            print(f"[DIFF] {p}")
        hint = f"（--fix 把{tag}覆盖到用户级；本仓残留副本与独立仓库需手工对齐）"
        if user_ahead:
            hint = "（用户级版本更新，需先更新权威源；--fix 已被拒绝）"
        print(f"结论：不同步{hint}")
        return 1
    print("结论：已比对的所有位置一致")
    return 0

if __name__ == "__main__":
    sys.exit(main())
