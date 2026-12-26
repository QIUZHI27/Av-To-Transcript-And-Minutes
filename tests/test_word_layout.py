"""Word 交付回归。仅需项目已有的 python-docx，不依赖模型或外部技能。"""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from docx import Document
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import docx_delivery
import word_layout


class WordLayout(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "交付"
        self.source = self.root / "总结-示例.md"
        self.source.write_text("# 示例\n\n## 观察\n\n保留**重点**\n- 简明\n> 结论\n"
                               "| 类别 | 下一步 |\n| --- | :---: |\n"
                               r"| 甲\|乙 | 补充最近一周的数据 |", encoding="utf-8-sig")

    def original(self, folder):
        src = folder / "原文.md"
        src.write_text("# 会议原文\n\n[1:23:45] 小王：**字面**\n\n## 不是标题\n\n"
                       "| 甲 | 乙 |\n| --- | --- |", encoding="utf-8")
        word_layout.render_word(src, src.with_suffix(".docx"), transcript=True)
        return src.with_suffix(".docx")

    def test_transcript_is_literal(self):
        doc = Document(self.original(self.root))
        self.assertEqual([p.text for p in doc.paragraphs],
                         ["会议原文", "[1:23:45] 小王：**字面**", "## 不是标题",
                          "| 甲 | 乙 |", "| --- | --- |"])
        self.assertFalse(doc.tables)
        self.assertTrue(doc.paragraphs[1].runs[1].bold)
        self.assertEqual(doc.paragraphs[2].style.name, "Normal")

    def test_centered_pages_for_transcript_and_fallback(self):
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        target = self.root / "附稿.docx"
        with patch("minutes_quality._skill_dir", return_value=None):
            word_layout.render_word(self.source, target)
        for path in (self.original(self.root), target):
            footer, = Document(path).sections[0].footer.paragraphs
            self.assertEqual(footer.alignment, WD_ALIGN_PARAGRAPH.CENTER)
            self.assertEqual(footer._p.xpath("./w:r/w:t/text()"), ["-", "-"])
            self.assertEqual(footer._p.xpath("./w:fldSimple/@w:instr"), ["PAGE"])
            self.assertEqual(footer._p[2].tag, qn("w:fldSimple"))

    def test_installed_layout_and_literal_bypass(self):
        scripts = self.root / "scripts"
        scripts.mkdir()
        (scripts / "meeting_layout.py").write_text(
            "from docx import Document\n"
            "def select_kind(source, text):\n"
            "    return 'summary' if source.name.startswith('总结') else 'document'\n"
            "def make_document(text, kind):\n"
            "    doc = Document()\n    doc.add_paragraph(kind + text.splitlines()[0])\n    return doc\n",
            encoding="utf8")
        target = self.root / "附件.docx"
        with patch("minutes_quality._skill_dir", return_value=self.root) as locate:
            self.original(self.root)
            locate.assert_not_called()
            word_layout.render_word(self.source, target)
            self.assertEqual(Document(target).paragraphs[0].text, "summary# 示例")
            other = self.root / "普通.md"
            other.write_text("# 另一篇", encoding="utf8")
            word_layout.render_word(other, target)
            self.assertEqual(Document(target).paragraphs[0].text, "另一篇")

    def test_old_or_missing_skill_has_no_page_markers(self):
        self.source.write_text("# 标题\n<!-- page -->\n## 议题\n内容", encoding="utf8")
        for skill in (None, self.root):
            with patch("minutes_quality._skill_dir", return_value=skill):
                target = self.root / "附件.docx"
                word_layout.render_word(self.source, target)
                self.assertEqual([p.text for p in Document(target).paragraphs], ["标题", "议题", "内容"])

    def test_structured_summary_and_cleanup(self):
        old = self.source.read_bytes()
        with patch("minutes_quality._skill_dir", return_value=None):
            original, summary = docx_delivery.deliver(self.out, self.original, self.source)
        self.assertEqual({original, summary}, set(self.out.iterdir()))
        self.assertEqual(summary.name, "总结-示例.docx")
        self.assertEqual(self.source.read_bytes(), old)
        doc = Document(summary)
        self.assertEqual([p.text for p in doc.paragraphs], ["示例", "观察", "保留重点", "简明", "结论"])
        self.assertEqual(doc.paragraphs[1].style.name, "Heading 1")
        self.assertTrue(doc.paragraphs[2].runs[1].bold)
        self.assertEqual(doc.paragraphs[3].style.name, "List Bullet")
        table, = doc.tables
        self.assertEqual(table.cell(1, 0).text, "甲|乙")
        self.assertGreater(table.columns[1].width, table.columns[0].width)
        self.assertTrue(table.rows[0]._tr.xpath("./w:trPr/w:tblHeader"))
        self.assertEqual(table.cell(0, 0)._tc.xpath("./w:tcPr/w:shd")[0].get(qn("w:val")), "clear")

    def test_preserves_agent_word(self):
        draft = self.root / "纪要.docx"
        doc = Document()
        doc.add_paragraph("自定义开篇").runs[0].italic = True
        doc.save(draft)
        before = draft.read_bytes()
        _, delivered = docx_delivery.deliver(self.out, self.original, draft)
        self.assertEqual(before, delivered.read_bytes())

    def test_invalid_draft_fails_before_transcribing(self):
        for content in (" \n", "|甲|乙|\n|---|---|\n|少一列|"):
            self.source.write_text(content, encoding="utf-8")
            renderer = Mock()
            with patch("minutes_quality._skill_dir", return_value=None), self.assertRaises(ValueError):
                docx_delivery.deliver(self.out, renderer, self.source)
            renderer.assert_not_called()
            self.assertFalse(list(self.out.iterdir()))

    def test_failed_save_preserves_existing_word(self):
        target = self.original(self.root)
        old = target.read_bytes()
        before = set(self.root.iterdir())
        with patch("docx.document.Document.save", side_effect=OSError("磁盘已满")):
            with self.assertRaises(OSError):
                word_layout.render_word(self.source, target)
        self.assertEqual(target.read_bytes(), old)
        self.assertEqual(before, set(self.root.iterdir()))

    def test_standalone_does_not_impose_sections_or_overwrite(self):
        self.source.write_text("一句话即可。", encoding="utf-8")
        self.out.mkdir()
        old = self.out / "总结-示例.docx"
        old.write_bytes(b"keep")
        subprocess.run([sys.executable, word_layout.__file__, self.source, "-o", self.out],
                       check=True, capture_output=True, timeout=30)
        new = self.out / "总结-示例（2）.docx"
        self.assertEqual({old, new}, set(self.out.iterdir()))
        self.assertEqual(old.read_bytes(), b"keep")
        self.assertEqual([p.text for p in Document(new).paragraphs], ["一句话即可。"])

    def test_cli_rejects_wrong_mode_type_and_multiple_companions(self):
        src = self.root / "录音.wav"
        src.touch()
        other = self.original(self.root)
        for args, code, message in (
            (["--companion-md", self.source], 30, "附稿需要 --docx-only"),
            (["--docx-only", "--companion-docx", self.source], 2, "请指定有效的 .docx 附稿文件"),
            (["--docx-only", "--companion-md", self.source, "--companion-docx", other], 2, "--companion-md"),
        ):
            with self.subTest(args=args):
                result = subprocess.run([sys.executable, "-X", "utf8", ROOT / "av_to_transcript_and_minutes.py",
                                         src, *args], capture_output=True, encoding="utf-8", timeout=30)
                self.assertEqual(result.returncode, code, result.stderr)
                self.assertIn(message, result.stderr)
                if other in args:
                    self.assertIn("--companion-docx", result.stderr)


if __name__ == "__main__":
    unittest.main()
