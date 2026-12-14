"""本地 Word 出稿。原文按字面排版，附稿的结构和强调由 Agent 在底稿中指定。"""
import argparse
import importlib.util
from pathlib import Path
import re
import tempfile
import unicodedata

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

import docx_delivery
from run_state import atomic_output


INK, ACCENT, MUTED = "20344A", "006963", "50687A"
TURN = re.compile(r"^(\[(?:\d+:){1,2}\d{2}\]\s*)([^：]+：)(.*)$")


def _run(p, text, *, size=11.5, color=INK, bold=False):
    r = p.add_run(text)
    r.font.name = "Calibri"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    r.bold = bold
    r.font.color.rgb = RGBColor.from_string(color)
    r.font.size = Pt(size)


def _inline(p, text, **style):
    for part in re.split(r"(\*\*[^*]+\*\*)", text):
        if part:
            if part.startswith("**") and part.endswith("**") and len(part) > 4:
                _run(p, part[2:-2], **dict(style, bold=True))
            else:
                _run(p, part, **style)


def _page(doc):
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin = section.right_margin = Cm(2.3)
    section.top_margin = section.bottom_margin = Cm(2.2)
    normal = doc.styles["Normal"].paragraph_format
    normal.space_after, normal.line_spacing = Pt(7), 1.4
    normal.widow_control = True
    section.footer_distance = Cm(.94)
    p = section.footer.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = Pt(16)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("-")
    page = OxmlElement("w:fldSimple")
    page.set(qn("w:instr"), "PAGE")
    p._p.append(page)
    p.add_run("-")


def _cells(line):
    if line.startswith("|") and line.endswith("|"):
        return [cell.strip().replace(r"\|", "|")
                for cell in re.split(r"(?<!\\)\|", line[1:-1])]
    return []


def _table(doc, rows):
    # 用每列最长单元格估计宽度，限制长段落对短字段的挤占。
    def width(text):
        return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)

    weights = [max(8, min(40, max(map(width, col)))) for col in zip(*rows)]
    table = doc.add_table(rows=0, cols=len(weights))
    table.autofit = False
    for column, weight in zip(table.columns, weights):
        column.width = Cm(16.4 * weight / sum(weights))
    for i, fields in enumerate(rows):
        row = table.add_row()
        if not i:
            row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for cell, field in zip(row.cells, fields):
            shade = OxmlElement("w:shd")
            shade.set(qn("w:val"), "clear")
            shade.set(qn("w:fill"), "EAF1FE" if not i else "FFFFFF")
            cell._tc.get_or_add_tcPr().append(shade)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = not i
            _inline(p, field, size=10 if len(weights) <= 4 else 9,
                    color="274F94" if not i else INK, bold=not i)


def _summary(doc, lines):
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line == "<!-- page -->":
            continue
        header = _cells(line)
        separator = _cells(lines[i].strip()) if header and i < len(lines) else []
        if (header and len(header) == len(separator)
                and all(re.fullmatch(r":?-{3,}:?", cell) for cell in separator)):
            rows = [header]
            i += 1
            while i < len(lines) and (fields := _cells(lines[i].strip())):
                if len(fields) != len(header):
                    raise ValueError(f"附稿第 {i + 1} 行表格列数与表头不符")
                rows.append(fields)
                i += 1
            _table(doc, rows)
        elif match := re.match(r"^(#{1,4})\s+(.+)$", line):
            level = len(match[1]) - 1
            p = doc.add_heading(level=level)
            p.paragraph_format.keep_with_next = True
            _inline(p, match[2], size=(21, 15, 13, 12)[level],
                    color=INK, bold=True)
        elif line.startswith(("- ", "* ")):
            _inline(doc.add_paragraph(style="List Bullet"), line[2:])
        elif line.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.5)
            _inline(p, line[2:], color="2368D8", bold=True)
        else:
            _inline(doc.add_paragraph(), line)


def _meeting_layout(source, text):
    """统一走已安装技能的版式。缺失或旧版技能保留原有独立出稿路径。"""
    from minutes_quality import _skill_dir

    skill = _skill_dir()
    script = skill / "scripts/meeting_layout.py" if skill else None
    if not script or not script.is_file():
        return None
    spec = importlib.util.spec_from_file_location("meeting_layout", script)
    layout = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(layout)
    kind = layout.select_kind(source, text)
    return layout.make_document(text, kind) if kind != "document" else None


def render_word(source: Path, target: Path, *, transcript=False):
    text = source.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ValueError(f"Word 底稿为空，未生成文件 {source.name}")
    if not transcript:
        meeting = _meeting_layout(source, text)
        if meeting is not None:
            with atomic_output(target) as stream:
                meeting.save(stream)
            return
    lines = text.splitlines()
    doc = Document()
    _page(doc)
    if transcript:
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            if i == 0 and line.startswith("# "):
                p = doc.add_heading(level=0)
                p.paragraph_format.keep_with_next = True
                _run(p, line[2:], size=20, bold=True)
            elif turn := TURN.match(line):
                p = doc.add_paragraph()
                _run(p, turn[1], size=10, color=MUTED)
                _run(p, turn[2], bold=True, color=ACCENT)
                _run(p, turn[3])
            else:
                _run(doc.add_paragraph(), line)
    else:
        _summary(doc, lines)
    with atomic_output(target) as stream:
        doc.save(stream)


def main():
    parser = argparse.ArgumentParser(description="单独生成总结稿或纪要 Word，重名另存")
    parser.add_argument("source", type=Path, help="Agent 编排的 UTF-8 Markdown 附稿")
    parser.add_argument("-o", "--output", type=Path, help="交付目录，默认与底稿同目录")
    args = parser.parse_args()
    folder = args.output or args.source.parent
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder, prefix=".av2m-") as tmp:
        draft = Path(tmp) / args.source.with_suffix(".docx").name
        render_word(args.source, draft)
        print(docx_delivery.publish(draft, folder))


if __name__ == "__main__":
    main()
