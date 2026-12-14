#!/usr/bin/env python3
"""meeting_index.py — 跨会议检索：把转写结果与结构化纪要收进 SQLite FTS5。

用途：回答“上次谁提过某个专名”“哪些会议定了这件事”。会议一多，
靠翻目录找文件就没有价值了，需要按内容检索。

跑法：
    python tools/meeting_index.py add out/                    # 递归索引整个输出目录
    python tools/meeting_index.py add out/会议原文-x.md
    python tools/meeting_index.py search 胚布 库龄
    python tools/meeting_index.py search 预算 --speaker 张会计 --since 2026-10
    python tools/meeting_index.py stats

设计取舍：先用 FTS5 而不是向量库。会议检索的典型查询是专名、人名、项目名，
关键词命中率高、结果可解释、零额外依赖；向量检索等有真实查询日志再评估。
索引默认落在 ~/.av2m/meetings.db，可用 AV2M_INDEX 覆盖。

依赖：只用标准库（sqlite3 自带 FTS5）。
"""
import argparse
import json
import math
import os
import re
import sqlite3
import sys
import time
from contextlib import closing
from functools import lru_cache
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent

SCHEMA = """
CREATE TABLE IF NOT EXISTS meetings (
  id INTEGER PRIMARY KEY,
  source TEXT UNIQUE NOT NULL,     -- 文件绝对路径，兼作幂等键
  title TEXT,
  path TEXT,
  kind TEXT,                       -- transcript / minutes
  indexed_at TEXT,
  mtime REAL,
  line_count INTEGER DEFAULT 0,
  action_item_count INTEGER DEFAULT 0
);
CREATE VIRTUAL TABLE IF NOT EXISTS segments USING fts5(
  source UNINDEXED,
  meeting_id UNINDEXED,
  speaker,
  ts,
  text,
  tokenize = 'trigram'
);
-- FTS5 的 meeting_id 为 UNINDEXED，单独按它删除需要全表扫描。
-- 当前写事务中连续插入的行共用一个区间，老库按文件增量补齐。
CREATE TABLE IF NOT EXISTS segment_ranges (
  meeting_id INTEGER PRIMARY KEY,
  first_rowid INTEGER NOT NULL,
  last_rowid INTEGER NOT NULL,
  mtime_ns INTEGER NOT NULL,
  size_bytes INTEGER NOT NULL
);
-- 行动项单独成表：跨会跟踪「哪些事还没做」靠它，全文检索查不出状态。
-- 由纪要的待办表解析而来，status 为空表示旧六列稿或未标状态。
CREATE TABLE IF NOT EXISTS action_items (
  id INTEGER PRIMARY KEY,
  meeting_id INTEGER NOT NULL,
  task TEXT NOT NULL,
  owner TEXT DEFAULT '',
  due TEXT DEFAULT '',
  priority TEXT DEFAULT '',
  status TEXT DEFAULT '',
  strength TEXT DEFAULT '',
  source TEXT DEFAULT '',
  source_file TEXT DEFAULT '',
  meeting_date TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_action_items_meeting ON action_items(meeting_id);
CREATE INDEX IF NOT EXISTS idx_action_items_status ON action_items(status);
CREATE INDEX IF NOT EXISTS idx_action_items_owner ON action_items(owner);
"""
# 分词器用 trigram 而不是 unicode61：中文没有词边界，unicode61 会把整句切成
# 一个大 token，"销售数据"这种子串查询永远命中不了。trigram 按三字滑动窗口建索引，
# 任意长度 ≥3 的中文子串都能匹配，代价是索引体积约翻倍（会议文本量级可接受）。


def index_path():
    return Path(os.environ.get("AV2M_INDEX") or (Path.home() / ".av2m" / "meetings.db"))


def connect(path=None):
    """返回 (连接, 实际库路径)。sqlite3.Connection 不允许附加属性，
    所以库路径靠元组带出，避免各命令各自推导默认路径导致打印与实际不一致。"""
    p = Path(path) if path else index_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(p), timeout=10)
    try:
        db.executescript(SCHEMA)
    except Exception:
        db.close()
        raise
    return db, str(p)


TIMESTAMP_RE = re.compile(r"^\[((?:\d+:)?\d+):(\d{2})\]\s*([^：:]+)[：:]\s*(.*)$")
MINUTES_HEADING_RE = re.compile(r"^#{1,3}\s+(.+)$")


def parse_transcript_json(path):
    """从 qwen_asr 的结构化 JSON 取逐段发言"""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return [], "transcript"
    rows = data.get("lines") or data.get("segments") or []
    if not isinstance(rows, list):
        raise ValueError("无效的转写段列表")
    result = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("无效的转写段")
        start = row.get("start_ms") or 0
        text = row.get("text") or ""
        if not isinstance(start, (float, int)) or not math.isfinite(start) or not isinstance(text, str):
            raise ValueError("无效的时间或文本")
        speaker = row.get("spk_name") or (f"说话人{row['spk']}" if row.get("spk") is not None else "单人")
        minutes, seconds = divmod(max(0, int(start)) // 1000, 60)
        h, m = divmod(minutes, 60)
        ts = (f"{h}:" if h else "") + f"{m:02d}:{seconds:02d}"
        result.append({"speaker": str(speaker), "ts": ts, "text": text})
    # 部分单人识别仅有全文。不要把普通配置、任务记录和其他 JSON 当作转写。
    if not result and path.name.startswith("转写结果") and isinstance(data.get("text"), str) and data["text"]:
        result.append({"speaker": "单人", "ts": "", "text": data["text"]})
    return result, "transcript"


def parse_transcript_md(path, text=None):
    """延续段沿用上一个发言块的时间和说话人，标题处停止归并。"""
    if text is None:
        text = path.read_text(encoding="utf-8", errors="replace")
    out, current = [], None
    for line in text.splitlines():
        line = line.strip()
        m = TIMESTAMP_RE.match(line)
        if m:
            prefix = m[1] if ":" in m[1] else m[1].zfill(2)
            current = {"speaker": m[3].strip(), "ts": f"{prefix}:{m[2]}", "text": m[4].strip()}
            out.append(current)
        elif line.startswith("#"):
            current = None
        elif line and current is not None:
            current["text"] += "\n" + line
    return out, "transcript"


def parse_minutes(path, text=None):
    """纪要 md：按小节切段，整节作为可检索块，避免逐句碎片化"""
    out, cur, buf = [], "概述", []
    if text is None:
        text = path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        m = MINUTES_HEADING_RE.match(line.strip())
        if m:
            if buf and "".join(buf).strip():
                out.append({"speaker": cur, "ts": "", "text": " ".join(buf).strip()})
            cur, buf = m.group(1).strip(), []
        elif line.strip():
            buf.append(line.strip())
    if buf and "".join(buf).strip():
        out.append({"speaker": cur, "ts": "", "text": " ".join(buf).strip()})
    return out, "minutes"


def load_source(path):
    suffix = path.suffix.lower()
    if suffix == ".json":
        return parse_transcript_json(path)
    if suffix == ".md":
        # 会议原文与纪要都可能是 md：带时间戳行的是原文，否则按纪要处理
        text = path.read_text(encoding="utf-8", errors="replace")
        segments, kind = parse_transcript_md(path, text)
        if segments:
            return segments, kind
        if path.name.startswith(("转写文稿-", "转写-")):
            blocks, _ = parse_minutes(path, text)
            return [dict(b, speaker="单人") for b in blocks], "transcript"
        return parse_minutes(path, text)
    return None, None


@lru_cache(maxsize=1)
def _validator(skill, modified):
    # 校验器按实际安装目录与修改时间复用，避免每份纪要重新加载模块。
    if __package__:
        from .minutes_quality import _load_validator
    else:
        from minutes_quality import _load_validator
    return _load_validator()


def _minutes_module():
    if __package__:
        from .minutes_quality import _skill_dir
    else:
        from minutes_quality import _skill_dir
    skill = _skill_dir()
    if skill:
        return _validator(skill, (skill / "scripts/validate_minutes.py").stat().st_mtime_ns)
    return None


def _action_items_of(vm, sections):
    """按校验器判定的 action_section 取行动项，会议类新稿返回空。

    2026-12-07 起会议类骨架不再出「待办事项」表（分工写进会议内容），
    写死 `sections["待办事项"]` 对新稿永远读空、对复盘/分层稿也读错节。
    定位交给 validate_minutes 的 _kind_action_section，历史稿带待办节时它已回填。
    """
    kind = vm.detect_kind(sections)
    section = vm._kind_action_section(kind)
    if section is None and sections.get("待办事项"):
        section = "待办事项"
    items, _header = vm.collect_action_items(sections.get(section) or [])
    return items


def extract_action_items(path):
    """从纪要 md 里抽行动项表（含状态/强度/出处）。无表时返回 []。

    注意：返回空既可能是「真没有行动项」（会议类新稿的常态），也可能是「技能没装好」。
    两者对跨会查询的含义完全不同，故解析失败要打印一行到 stderr，
    不要让 except 静默吞掉——上一版就是把拆分返回值变更导致的 TypeError 吞了，
    待办索引空了一整轮没人发现（实测）。
    """
    vm = _minutes_module()
    if vm is None:
        print("[meeting_index] 未找到 meeting-notes-expert 技能，行动项抽取降级为空 "
              "（可用 MEETING_SKILL_DIR 指定）", file=sys.stderr)
        return []
    try:
        blocks = vm.parse_md(path.read_text(encoding="utf-8", errors="replace"))
        _basic, sections, _tbl, _unknown = vm.split_sections(blocks)
        return _action_items_of(vm, sections)
    except Exception as e:
        print(f"[meeting_index] 行动项抽取失败（{type(e).__name__}: {e}），本条按空处理；"
              f"技能版本可能与解析口径不匹配", file=sys.stderr)
        return []


def _meeting_date_of(basic):
    raw = (basic or {}).get("会议时间", "")
    m = re.search(r"(\d{4})\s*[-/年]\s*(\d{1,2})\s*[-/月]\s*(\d{1,2})", raw)
    return f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}" if m else ""


def extract_minutes_meta(path):
    """返回 (会议日期, 行动项行列表)。日期用于「上期未完成项」按时序排序。

    split_sections 返回 4 值，早前这里按 3 值解包、异常又被 except 吞掉，
    结果是每次建索引都静默拿到空日期与空行动项（实测确认）。
    """
    try:
        vm = _minutes_module()
        if vm is None:
            print("[meeting_index] 未找到纪要技能，跳过行动项抽取", file=sys.stderr)
            return "", []
        blocks = vm.parse_md(path.read_text(encoding="utf-8", errors="replace"))
        basic, sections, _tbl, _unknown = vm.split_sections(blocks)
        return _meeting_date_of(basic), _action_items_of(vm, sections)
    except Exception as e:
        print(f"[meeting_index] 纪要元数据抽取失败（{type(e).__name__}: {e}），"
              f"本条日期与行动项按空处理", file=sys.stderr)
        return "", []


def collect_files(root):
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob("*")
                  if p.suffix.lower() in (".md", ".json") and p.is_file()
                  and not p.name.startswith((".av-", "_asr_job", "manifest", "speaker_db")))


def _delete_segments(db, row):
    mid, _, count, first, last, _, _ = row
    if first is not None and last - first + 1 == count:
        removed = db.execute("DELETE FROM segments WHERE rowid BETWEEN ? AND ? AND meeting_id = ?",
                             (first, last, mid)).rowcount
        if removed == count:
            return
    # 老库、旧程序重建过的文件或区间失效时，仍按归属完整清理。
    db.execute("DELETE FROM segments WHERE meeting_id = ?", (mid,))


def _index_file(db, f, force):
    src = str(f)
    stamp = f.stat()
    mtime = stamp.st_mtime

    def lookup():
        return db.execute(
            "SELECT m.id,m.mtime,m.line_count,r.first_rowid,r.last_rowid,r.mtime_ns,r.size_bytes "
            "FROM meetings m LEFT JOIN segment_ranges r ON m.id=r.meeting_id WHERE m.source=?",
            (src,)).fetchone()

    def unchanged(row):
        # 老库没有区间，保持原时间戳判定，避免升级时逐份扫描全库。
        return (not force and row and row[1] == mtime and
                (row[3] is None or row[5:] == (stamp.st_mtime_ns, stamp.st_size)))

    row = lookup()
    if unchanged(row):
        return "skipped"
    segs, kind = load_source(f)
    if not segs and not (row and f.suffix.lower() == ".md" and stamp.st_size == 0):
        return None
    mdate, items = extract_minutes_meta(f) if segs and kind == "minutes" else ("", [])
    items = [it for it in items if it["task"]]
    # 解析和文件 IO 在写事务外，每份文件独立提交。取得写锁后重新检查并发更新。
    with db:
        db.execute("BEGIN IMMEDIATE")
        current = f.stat()
        if (current.st_mtime_ns, current.st_size) != (stamp.st_mtime_ns, stamp.st_size):
            raise ValueError("索引期间文件已变化，请重试")
        row = lookup()
        if unchanged(row):
            return "skipped"
        if not segs:
            if row:
                _delete_segments(db, row)
                for table in ("segment_ranges", "action_items"):
                    db.execute(f"DELETE FROM {table} WHERE meeting_id=?", (row[0],))
                db.execute("DELETE FROM meetings WHERE id=?", (row[0],))
            return "cleared"
        fields = (f.stem, str(f.parent), kind, time.strftime("%Y-%m-%d %H:%M:%S"),
                  mtime, len(segs), len(items))
        if row:
            mid = row[0]
            _delete_segments(db, row)
            db.execute("DELETE FROM action_items WHERE meeting_id = ?", (mid,))
            db.execute("UPDATE meetings SET title=?,path=?,kind=?,indexed_at=?,mtime=?,"
                       "line_count=?,action_item_count=? WHERE id=?", (*fields, mid))
        else:
            mid = db.execute(
                "INSERT INTO meetings(source,title,path,kind,indexed_at,mtime,line_count,action_item_count)"
                " VALUES(?,?,?,?,?,?,?,?)", (src, *fields)).lastrowid
        db.executemany(
            "INSERT INTO segments(source,meeting_id,speaker,ts,text) VALUES(?,?,?,?,?)",
            ((src, mid, s["speaker"], s["ts"], s["text"]) for s in segs))
        last = db.execute("SELECT last_insert_rowid()").fetchone()[0]
        db.execute("INSERT OR REPLACE INTO segment_ranges VALUES(?,?,?,?,?)",
                   (mid, last - len(segs) + 1, last, stamp.st_mtime_ns, stamp.st_size))
        db.executemany(
            "INSERT INTO action_items(meeting_id,task,owner,due,priority,status,"
            "strength,source,source_file,meeting_date) VALUES(?,?,?,?,?,?,?,?,?,?)",
            ((mid, it["task"], it["owner"], it["due"], it["priority"],
              it["status"], it["strength"], it["source"], src, mdate) for it in items))
    return "added"


def cmd_add(ns):
    root = Path(ns.path).expanduser().resolve()
    if not root.exists():
        raise SystemExit(f"路径不存在：{root}")
    db, db_path = connect(ns.db)
    added = skipped = cleared = 0
    with closing(db):
        for f in collect_files(root):
            try:
                result = _index_file(db, f.resolve(), ns.force)
            except (ValueError, OSError) as exc:
                print(f"[跳过] {f.name}：{exc}", file=sys.stderr)
                continue
            added += result == "added"
            skipped += result == "skipped"
            cleared += result == "cleared"
        total = db.execute("SELECT COUNT(*) FROM meetings").fetchone()[0]
    print(f"索引完成：新增/更新 {added}，未变化跳过 {skipped}，清空 {cleared}，库内共 {total} 份（{db_path}）")
    return 0


def _literal_pattern(term):
    return "%" + term.replace("!", "!!").replace("%", "!%").replace("_", "!_") + "%"


def cmd_search(ns):
    db, _db_path = connect(ns.db)
    with closing(db):
        # trigram 分词下 MATCH 支持子串；多词用 AND 连接体现"同时出现"的意图。
        # 两字及以下的词 trigram 覆盖不到，退回 LIKE 子串扫描（会议量级可接受）。
        short = [t for t in ns.query if len(t) < 3]
        long_terms = [t for t in ns.query if len(t) >= 3]
        where, params = [], []
        if long_terms:
            where.append("segments MATCH ?")
            params.append(" AND ".join('"' + t.replace('"', '""') + '"' for t in long_terms))
        for t in short:
            where.append("s.text LIKE ? ESCAPE '!'")
            params.append(_literal_pattern(t))
        sql = ("SELECT m.title, m.kind, s.speaker, s.ts, s.text, m.path "
               "FROM segments s JOIN meetings m ON m.id = s.meeting_id "
               "WHERE " + (" AND ".join(where) if where else "1=1"))
        if ns.speaker:
            sql += " AND s.speaker LIKE ? ESCAPE '!'"
            params.append(_literal_pattern(ns.speaker))
        if ns.since:
            sql += " AND m.mtime >= ?"
            params.append(time.mktime(time.strptime(ns.since + "-01", "%Y-%m-%d")))
        if long_terms:
            sql += " ORDER BY rank"
        else:
            sql += " ORDER BY m.mtime DESC"
        sql += " LIMIT ?"
        params.append(ns.limit)
        rows = db.execute(sql, params).fetchall()
        if not rows:
            print("没有命中")
            return 1
        for title, kind, speaker, ts, text, folder in rows:
            head = f"{title}"
            if ts:
                head += f" [{ts}]"
            if speaker:
                head += f" {speaker}"
            snippet = text[:180].replace("\n", " ")
            print(f"{head}\n    {snippet}\n    {folder}")
        print(f"\n命中 {len(rows)} 条")
        return 0


def cmd_open(ns):
    """查未完成的行动项（跨会跟踪）。status 为「完成」「取消」的排除。"""
    db, db_path = connect(ns.db)
    with closing(db):
        where = ["COALESCE(a.status, '') NOT IN ('完成', '取消')"]
        params = []
        if ns.owner:
            where.append("a.owner LIKE ? ESCAPE '!'")
            params.append(_literal_pattern(ns.owner))
        if ns.topic:
            where.append("a.task LIKE ? ESCAPE '!'")
            params.append(_literal_pattern(ns.topic))
        if ns.since:
            where.append("a.meeting_date >= ?")
            params.append(ns.since)
        sql = ("SELECT a.task, a.owner, a.due, a.status, a.strength, a.meeting_date, "
               "m.title, m.path FROM action_items a "
               "JOIN meetings m ON m.id = a.meeting_id "
               "WHERE " + " AND ".join(where) +
               " ORDER BY a.meeting_date DESC, a.id LIMIT ?")
        params.append(ns.limit)
        rows = db.execute(sql, params).fetchall()
        if not rows:
            print(f"没有未完成的行动项（{db_path}）")
            return 0
        print(f"未完成行动项 {len(rows)} 条（{db_path}）")
        for task, owner, due, status, strength, mdate, title, path in rows:
            extra = []
            if status:
                extra.append(status)
            if strength == "软性":
                extra.append("软性承诺")
            if due:
                extra.append(f"原定 {due}")
            print(f"  [{mdate or '日期未记录'}] {owner or '待定'} · {task}"
                  + (f"（{'，'.join(extra)}）" if extra else ""))
            print(f"      {title}  {path}")
        return 0


def cmd_stats(ns):
    db, db_path = connect(ns.db)
    with closing(db):
        n = db.execute("SELECT COUNT(*) FROM meetings").fetchone()[0]
        segs = db.execute("SELECT COUNT(*) FROM segments").fetchone()[0]
        try:
            acts = db.execute("SELECT COUNT(*) FROM action_items").fetchone()[0]
            opens = db.execute("SELECT COUNT(*) FROM action_items WHERE "
                               "COALESCE(status, '') NOT IN ('完成', '取消')").fetchone()[0]
        except sqlite3.OperationalError:
            acts = opens = 0
        print(f"库：{db_path}\n会议/文稿 {n} 份，可检索块 {segs} 条，行动项 {acts} 条（未完成 {opens}）")
        for title, kind, lines, at in db.execute(
                "SELECT title, kind, line_count, indexed_at FROM meetings ORDER BY mtime DESC LIMIT 10"):
            print(f"  {at}  {kind:10s} {lines:4d} 段  {title}")
        return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="跨会议检索：SQLite FTS5 索引与查询")
    # --db 挂在顶层与每个子命令上（父解析器共享），两种位置都能写：
    # `--db x add y` 与 `add y --db x` 都合法。子命令用 SUPPRESS 作默认值，
    # 否则它会用 None 覆盖父级已解析出的值——那正是「传了 --db 却静默落到默认库」的原因
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", default=argparse.SUPPRESS,
                        help=f"索引库路径（默认 {index_path()}）")
    ap.add_argument("--db", default=None, help=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_add = sub.add_parser("add", parents=[common],
                           help="索引文件或目录（幂等：按 mtime 跳过未变化的文件）")
    p_add.add_argument("path")
    p_add.add_argument("--force", action="store_true", help="忽略 mtime 强制重建")
    p_add.set_defaults(func=cmd_add)

    p_s = sub.add_parser("search", parents=[common], help="检索")
    p_s.add_argument("query", nargs="+", help="关键词（多个词按 AND）")
    p_s.add_argument("--speaker", default=None, help="按说话人过滤")
    p_s.add_argument("--since", default=None, metavar="YYYY-MM", help="只查该月及之后的文件")
    p_s.add_argument("--limit", type=int, default=20)
    p_s.set_defaults(func=cmd_search)

    p_st = sub.add_parser("stats", parents=[common], help="库概况")
    p_st.set_defaults(func=cmd_stats)

    p_o = sub.add_parser("open", parents=[common],
                         help="查未完成的行动项（跨会跟踪；已完成与已取消的排除）")
    p_o.add_argument("--owner", default=None, help="按责任人过滤")
    p_o.add_argument("--topic", default=None, help="按事项关键词过滤")
    p_o.add_argument("--since", default=None, metavar="YYYY-MM-DD", help="只查该日期及之后的会议")
    p_o.add_argument("--limit", type=int, default=30)
    p_o.set_defaults(func=cmd_open)

    ns = ap.parse_args(argv)
    # 顶层 --db 与子命令 --db 共用同一 dest：子命令未给时父级值生效，
    # 两者都不给才落默认路径
    if getattr(ns, "db", None) is None:
        ns.db = None
    if getattr(ns, "limit", 1) < 1:
        ap.error("--limit 必须大于 0")
    return ns.func(ns)


if __name__ == "__main__":
    raise SystemExit(main())
