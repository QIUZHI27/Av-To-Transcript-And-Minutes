"""合成文本回归。无需录音、网络或推理设备。"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "skills/funasr-transcribe/scripts"))
import test_quality_baseline as baseline
import av_to_transcript_and_minutes as pipe
import benchmark_quality as bench
from scripts import make_fixtures, meeting_launcher
import minutes_eval as ev
import minutes_quality as quality
from overlap_review import _coincident, candidates, exclusive_chunk, review


def row(spk, text, start=0, end=3000, conf=.99):
    return dict(spk=spk, text=text, start_ms=start, end_ms=end, confidence=conf)


class Transcript(unittest.TestCase):
    def test_keep_answers(self):
        for answer in ("ERP。", "OK", "API", "好。", "对。", "合同抬头是株式会社サクラ，请勿写错。"):
            self.assertIn(answer, pipe.meeting_md({"lines": [row(0, answer)]}, "test"))

    def test_raw_does_not_edit(self):
        lines = [row(0, "嗯，周五发货。"), row(1, "不行。", 3000, 3600),
                 row(0, "再议。", 3600, 4000), dict(row(0, "嗯。", 4000, 4100), raw_text="うん。")]
        text = pipe.meeting_md({"lines": lines}, "test", drop_noise=False, merge_gap_ms=0)
        self.assertEqual(text.count("] 说话人"), 4)
        for wanted in ("嗯，周五发货。", "[00:03] 说话人1：不行。", "うん。"):
            self.assertIn(wanted, text)

    def test_same_text_and_cleaned_filler(self):
        lines = [row(0, "明天发货。", conf=.3), row(1, "明天发货。", 4000, 6100),
                 row(2, "嗯，月底结算。", 9000, 11100, .2)]
        text = pipe.meeting_md({"lines": lines}, "test", .6)
        self.assertEqual(text.count("【待校对】"), 2)
        self.assertIn("说话人0：明天发货。　【待校对】", text)
        self.assertIn("说话人2：月底结算。　【待校对】", text)
        self.assertNotIn("说话人1：明天发货。　【待校对】", text)

    def test_continuation_mark(self):
        lines = [row(0, "测"*199+"。"), row(0, "月底结算。", 3100, 5000, .1)]
        self.assertIn("。\n\n月底结算。　【待校对】", pipe.meeting_md({"lines": lines}, "x", .6))

    def test_inline_mark(self):
        lines = [row(0, "明天发货。"), row(1, "稍等。", 3000, 3300, .1), row(0, "再商量。", 3400, 4200)]
        text = pipe.meeting_md({"lines": lines}, "x", .6)
        self.assertIn("〔说话人1：稍等。〕", text)
        self.assertEqual(text.count("【待校对】"), 1)


class LocalCases(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class Minutes(LocalCases):
    def setUp(self):
        super().setUp()
        if not quality._skill_dir():
            self.skipTest("未安装独立纪要技能")
        self.note = self.root / "纪要-样例.md"
        self.sample = "[1:01:35] 甲：陈工负责采购材料，预算为 3768 万元，折扣为 15%。"
        self.body = self.sample.split("：", 1)[1]

    def report(self, body, src=None):
        self.note.write_text("# 会议纪要\n\n## 会议结论\n\n同意采购。\n\n## 会议内容\n\n" + body,
                             encoding="utf8")
        return ev.evaluate(self.note, self.sample if src is None else src)

    def test_read_word_and_markdown(self):
        import word_layout
        md = self.root / "原文-样例.md"
        md.write_text("# 会议原文：样例\n\n" + self.sample, encoding="utf8")
        docx = md.with_suffix(".docx")
        word_layout.render_word(md, docx, transcript=True)
        for src in (md, docx):
            text = quality.read_source_text(src)
            self.assertIn(self.body, text)
            report = self.report(self.body, text)
            self.assertEqual(report["verdict"], "pass", report)
            self.assertEqual(report["metrics"]["fact_coverage"], 1)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ev.main([str(self.note), "--source", str(src), "--gate"]), 0)
        docx.write_bytes(b"not word")
        with self.assertRaises(ValueError):
            quality.read_source_text(docx)
        md.write_text(" \n", encoding="utf-8")
        for source in (md, docx, self.root / "missing.md"):
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ev.main([str(self.note), "--source", str(source), "--gate"]), 2)

    def test_six_section_minutes(self):
        import check_minutes_dup as dup
        import meeting_index
        import word_layout
        example = quality._skill_dir() / "references/agenda-example.md"
        if not example.is_file():
            self.skipTest("需要纪要技能 v1.28.0 的六节示例")
        draft = example.read_text(encoding="utf-8")
        src = ("林晓负责完成试样，周宁协办。陈雨负责核对色差，林晓协办。周宁负责寄出样品。"
               "统一验收标准，两种颜色合并寄送。")
        docx = self.note.with_suffix(".docx")
        self.note.write_text(draft, encoding="utf-8")
        word_layout.render_word(self.note, docx)
        for path in (self.note, docx):
            report = ev.evaluate(path, src)
            self.assertEqual(report["verdict"], "pass", report)
            self.assertTrue(report["checks"]["agenda_structure"])
            metrics = report["metrics"]
            self.assertEqual(metrics["section_presence"], 1.0)
            self.assertEqual(metrics["n_decisions"], 3)
            self.assertEqual(metrics["n_action_items"], 3)
            self.assertEqual(metrics["invented_number_list"], [])
            self.assertIsNone(metrics["source_coverage"])
            self.assertIsNone(metrics["status_filled"])
            self.assertNotIn("状态填写率", ev.render_report(report))
            date, rows = meeting_index.extract_minutes_meta(path)
            self.assertEqual(date, "2026-12-16")
            self.assertEqual(len(rows), 3)
            self.assertEqual([it["collaborator"] for it in rows], ["周宁", "林晓", "—"])
            self.assertEqual(meeting_index.extract_action_items(path), rows)
            body = dup.read_any(path)
            self.assertFalse(dup.find_dups(body))
            self.assertTrue(dup.find_dups(body + "\n客户希望在订货前确认面料的手感和颜色。"))
        swapped = draft.replace("| 完成试样 | 林晓 | 周宁 |", "| 完成试样 | 周宁 | 林晓 |")
        self.note.write_text(swapped, encoding="utf-8")
        report = ev.evaluate(self.note, src)
        self.assertEqual(report["verdict"], "fail")
        self.assertIn("周宁", report["metrics"]["owner_issues"][0])
        self.note.write_text(draft.replace("协办人", "优先级"), encoding="utf-8")
        self.assertFalse(ev.evaluate(self.note, src)["checks"]["agenda_structure"])

    def test_hour_and_range(self):
        for anchor in ("[1:01:35]", "[00:35]", "（1:00:12–1:01:35）", "01:01:20,000 --> 01:01:35,000"):
            report = self.report(self.body.replace("15%", "35%"), anchor+" 甲："+self.body)
            self.assertIn("35", report["metrics"]["invented_number_list"])

    def test_unit_object_and_owner_mismatch(self):
        for changed in ("折扣为 3768%。", "预算为 15 万元。", "王工负责采购材料。"):
            self.assertEqual(self.report(changed)["verdict"], "fail")
        rep = self.report("预算为 15 万元。", "[00:41] 甲：折扣为百分之十五。")
        self.assertEqual(rep["metrics"]["fact_coverage"], 0)
        self.assertFalse(rep["checks"]["number_context"])
        sample = self.sample + "\n[1:02:00] 乙：王工负责复核合同。"
        rep = self.report("王工负责采购材料。", sample)
        self.assertTrue(rep["metrics"]["owner_issues"])
        self.assertEqual(rep["metrics"]["owner_groundedness"], 0)
        self.assertIsNone(rep["metrics"]["source_coverage"])
        self.assertIn("未评估", ev.render_report(rep))
        self.assertIsNone(self.report("本周讨论交期。")["metrics"]["owner_groundedness"])
        self.assertIsNone(self.report("项目已经完成。")["metrics"]["owner_groundedness"])
        self.assertIsNone(rep["metrics"]["owner_filled"])
        same_turn = "[00:50] 甲：由王工负责复核合同，陈工负责采购材料。"
        self.assertEqual(self.report("王工负责采购材料。",same_turn)["verdict"], "fail")
        self.assertEqual(self.report("由王工负责复核合同。",same_turn)["verdict"], "pass")


class Benchmark(LocalCases):
    def test_scores(self):
        ref = [row("甲", "明天发货"), row("乙", "月底结算", 3000, 6000)]
        self.assertEqual(bench.cpwer(ref, ref[:1]), .5)
        self.assertEqual(bench.cpwer(ref, []), 1)
        self.assertEqual(bench.cpwer(ref[:1], ref), 1)
        self.assertIsNone(bench.cpwer([*ref, row(2, "")], ref))
        with patch.object(bench, "edit_distance", wraps=bench.edit_distance) as edit:
            data = [row(i, str(i)) for i in range(7)]
            self.assertEqual(bench.cpwer(data, data), 0)
            self.assertEqual(edit.call_count, 49)
        data.append(row(7, "新增"))
        self.assertEqual(bench.cpwer(data, data[::-1]), 0)

    def test_short_phrase_boundaries_and_identity(self):
        anchors = [dict(row("A", "主讲人说明今天的外出安排", 0, 4000), anchor=True),
                   dict(row("B", "下面请我介绍准备工作", 5000, 9000), anchor=True)]
        audio = [dict(s, spk=i) for i, s in zip((7, 2), anchors)]

        def score(ref, hyp):
            return bench.overlap_metrics(anchors + ref, audio + hyp)["short_recall"]

        for target, got in (("好", "不好。"), ("同意", "不同意"), ("行", "不行。"), ("能", "不能。")):
            self.assertEqual(score([row("B", target, 500, 1000)], [row(2, got, 550, 970)]), 0)
        ref = [row("B", "我不同意。", 500, 1600)]
        fragments = [row(2, "我不。", 500, 950), row(2, "同意。", 1010, 1600)]
        self.assertEqual(score(ref, fragments[::-1]), 1)
        self.assertEqual(score([row("B", "同意。", 500, 1600)], fragments), 0)
        for hyp in ([], [row(7, "我不同意。", 600, 1300)], [row(2, "我不同意", 1600, 2100)],
                    [fragments[0], row(2, "同意", 1151, 1600)]):
            self.assertEqual(score(ref, hyp), 0)
        repeated = [row("B", "收到", 500, 800), row("B", "收到", 1200, 1500)]
        self.assertEqual(score(repeated, [row(2, "收到。", 500, 1500)]), .5)
        self.assertEqual(score(repeated, [dict(s, spk=2) for s in repeated]), 1)
        self.assertEqual(bench.anchor_mapping(anchors, audio), {"A": 7, "B": 2})
        for hyp in (audio[:1], [dict(s, spk=2) for s in audio], audio + [dict(audio[0], spk=2)],
                    [audio[0], *[dict(audio[1], end_ms=6200)] * 2]):
            self.assertFalse(bench.anchor_mapping(anchors, hyp))

    def test_short_inside_aligned_turn(self):
        from overlap_review import aligned_pauses
        target = row("B", "可以", 500, 1200)
        segment = row(1, "可以，继续讲", 500, 4100)
        stamp = dict(tokens=list("可以继续讲"), ts=[[30, 240], [280, 590], [1600, 1900],
                                                       [1930, 2210], [2360, 2500]])
        self.assertEqual(bench.short_matches([target], [segment], {"B": 1}), [False])
        pauses = aligned_pauses(segment, stamp)
        self.assertEqual(pauses, [[3, 1090, 2100]])
        timed = dict(segment, overlap_pauses=pauses)
        self.assertEqual(bench.short_matches([target], [timed], {"B": 1}), [True])
        self.assertEqual(bench.short_matches([row("B", "可以", 2100, 3300)], [timed], {"B": 1}), [False])
        spaced = dict(segment, text="可以， 继续讲")
        spaced["overlap_pauses"] = aligned_pauses(spaced, stamp)
        self.assertEqual(bench.short_matches([target], [spaced], {"B": 1}), [True])
        for line in (dict(segment, text="可以继续讲"), dict(segment, text="不可以，继续讲"),
                     dict(segment, text="可以，+继续讲")):
            self.assertEqual(aligned_pauses(line, stamp), [])
        stamp["ts"][2][0] = 1089
        self.assertEqual(aligned_pauses(segment, stamp), [])
        for bad in ([[3, 1000, 1100]], [[1, 1000, 2000]], [[3, 1090, 4500]]):
            with self.assertRaises(ValueError):
                list(bench.timed_phrases([dict(segment, overlap_pauses=bad)]))

    def test_short_target_limits(self):
        lead = row(1, "今天下午我们安排小组讨论", 0, 4000)
        valid = row(2, "一二三四五六七八", 1000, 3500)
        self.assertEqual(bench.short_targets([lead, valid]), [valid])
        for update in (dict(end_ms=3501), dict(spk=1), dict(text="第一二三四五六七八"),
                       dict(text="。"), dict(start_ms=4000, end_ms=4500)):
            ref = [lead, dict(valid, **update)]
            self.assertEqual(bench.short_targets(ref), [])
            self.assertIsNone(bench.overlap_metrics(ref, ref)["short_recall"])

    def test_short_audio_plan_and_fail_closed(self):
        lengths = [4000, 4000] + [4000, 900] * 12
        mixed = make_fixtures.short_plan(lengths)
        sequential = make_fixtures.short_plan(lengths, control=True)
        self.assertEqual(len(bench.short_targets(mixed)), 12)
        self.assertFalse(bench.short_targets(sequential))
        self.assertEqual([(s["spk"], s["text"]) for s in mixed], [(s["spk"], s["text"]) for s in sequential])
        targets = bench.short_targets(mixed)
        self.assertEqual([s["case_id"] for s in targets], list(range(1, 13)))
        self.assertEqual({(s["scenario"], s["position"]) for s in targets},
                         {(kind, pos) for kind in ("抢话", "短回复", "反对意见") for pos in ("句尾", "句中")})
        for bad in ([], lengths[:-1], lengths[:-1] + [2501], lengths[:-1] + [0]):
            with self.assertRaises(ValueError):
                make_fixtures.short_plan(bad)
        with patch.object(baseline, "FIXTURES", self.root), patch.object(baseline, "run_pipeline") as run:
            with patch.object(sys, "argv", ["qa", "--only", "short", "--no-generate"]), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertNotEqual(baseline.main(), 0)
            wav = self.root / "short.wav"
            wav.write_bytes(b"stale")
            with self.assertRaises(ValueError):
                baseline.ensure_fixtures(True, "short")
            ref = self.root / "short.wav.ref.json"
            ref.write_text(json.dumps(dict(speakers=mixed, control=False, voices=make_fixtures.SHORT_VOICES,
                                           audio_sha256="wrong")), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "标注不匹配"):
                baseline.read_short_fixture(False)
            with patch.object(bench, "run_pipeline") as predict:
                self.assertIn("指纹不一致", bench.evaluate_one(wav, ref)["error"])
                predict.assert_not_called()
            run.assert_not_called()

    def test_short_profiles_and_clicks(self):
        for key in ("library", "sports"):
            raw = key + "-original"
            self.assertEqual(make_fixtures.short_spec(key), make_fixtures.short_spec(raw))
            self.assertNotEqual(make_fixtures.short_dir(self.root, key), make_fixtures.short_dir(self.root, raw))
            lengths = [4000, 4000] + [4000, 900] * 12
            mixed = make_fixtures.short_plan(lengths, profile=key)
            self.assertEqual(len(bench.short_targets(mixed)), 12)
            self.assertEqual(mixed, make_fixtures.short_plan(lengths, profile=raw))
            with patch.object(baseline, "FIXTURES", self.root):
                (self.root / "short.wav").write_bytes(b"stale")
                self.assertFalse(baseline.ensure_fixtures(False, "short", profile=key))
        self.assertEqual(make_fixtures.short_turns("library")[5], ("A", "知道啦。"))
        with self.assertRaises(ValueError):
            make_fixtures.short_spec("missing")
        clean = make_fixtures._clean_bounds
        head = list(range(50))
        rms = [1.] * 50 + [0.] * 42 + [.08, .07]
        self.assertEqual(clean(head + [92, 93], rms, None), head)
        self.assertEqual(clean(head + [92], rms, None), head)
        for tail, signal in (([92, 93], [1., .06]), ([92, 93, 94], [.07]*3)):
            self.assertEqual(clean(head+tail, rms[:92]+signal, None), head+tail)
        self.assertEqual(clean(head+[70], rms, None), head+[70])
        self.assertEqual(clean(head + [70, 71], rms[:70]+[1., 1.], (52, 69)), head)
        for active, pause in ((head, (40, 50)), (head+[60], (49, 62)),
                              (head+[68, 85], (48, 86)), (head+[72], (100, 110))):
            with self.assertRaises(ValueError):
                clean(active, rms, pause)

    def test_reviewed_identity_raw_cache_and_short_score(self):
        rows = make_fixtures.short_plan([4000, 4000] + [4000, 900] * 12, True, "library")
        ref = {"control": True, "audio_sha256": "x", "speakers": rows}
        original = [dict(s, spk=int(s["spk"] == "B")) for s in rows]
        original[-1].update(spk=1, review_spk=0)
        original[17].update(text="性格。", review_text="行。")
        original[5].update(text="知道了。")
        raw = [dict(s) for s in original]
        pipe.apply_transcript_reviews(raw, raw=True)
        self.assertEqual((raw[-1]["spk"], raw[17]["text"]), (1, "性格。"))
        lines = [dict(s) for s in original]
        payload = dict(lines=lines, engine="Qwen3-ASR-test", _runtime=dict(device="cuda:0"))
        pipe.apply_name_overrides(payload, "0=甲,1=乙")
        pipe.apply_transcript_reviews(lines)
        self.assertEqual((lines[-1]["spk"], lines[-1]["spk_name"], lines[-1]["unreviewed_spk"]), (0, "甲", 1))
        self.assertEqual(lines[17]["unreviewed_text"], "性格。")
        self.assertEqual(lines[-1]["start_ms"], raw[-1]["start_ms"])
        before, after = [baseline.score_short(ref, payload, raw=flag) for flag in (True, False)]
        self.assertEqual((before["hits"], after["hits"]), (9, 11))
        self.assertFalse(after["cases"][1]["hit"])  # 啦与了不能互换
        self.assertTrue(baseline.control_changes_ok(payload, before, after, True))
        self.assertFalse(baseline.control_changes_ok(payload, before, after, False))
        self.assertFalse(baseline.control_changes_ok(dict(payload, overlaps=[(1, 2)]), before, after, True))
        self.assertFalse(baseline.control_changes_ok(payload, after, before, True))
        extra = dict(lines[-1], text="不同意。")
        self.assertFalse(baseline.control_changes_ok(dict(payload, lines=lines+[extra]), before, after, True))
        lines[0]["unreviewed_text"] = "额外改动"
        self.assertFalse(baseline.control_changes_ok(payload, before, after, True))
        with self.assertRaises(ValueError):
            pipe.apply_transcript_reviews([dict(raw[0], review_spk=9)])
        self.assertNotEqual(pipe.asr_cache_name(extra=["--short-confirm-aed"]),
                            pipe.asr_cache_name(extra=["--short-confirm-aed", "--review-short-turns"]))

    def test_review_cache_and_overlap_history(self):
        original = [dict(start_ms=2200, end_ms=2300)]
        reviewed = [dict(start_ms=2120, end_ms=2380)]
        raw = dict(overlaps=original, review_overlaps=reviewed)
        pipe.apply_overlap_review(raw, raw=True)
        self.assertEqual(raw, dict(overlaps=original, review_overlaps=reviewed))
        for old in (original, []):
            payload = dict(review_overlaps=reviewed, **({"overlaps": old} if old else {}))
            pipe.apply_overlap_review(payload)
            self.assertEqual(payload, dict(overlaps=reviewed, unreviewed_overlaps=old))
        for extra in ([], ["--short-confirm-aed"], ["--short-confirm-aed", "--review-short-turns"]):
            opts = dict(extra=extra)
            cache, job = pipe.asr_cache_name(extra=extra), pipe.state.job_key(opts)
            with patch.object(pipe.state, "review_key", lambda args: args):
                same = "--review-short-turns" not in extra
                self.assertEqual(cache == pipe.asr_cache_name(extra=extra), same)
                self.assertEqual(job == pipe.state.job_key(opts), same)
            self.assertEqual(job, pipe.state.job_key(dict(extra=extra+["--max-cps", "19"])))

    def test_review_keeps_rttm_speaker_and_current_name(self):
        for names, expected in ((None, "spk1"), ("0=甲,1=乙", "乙"), ("0=甲,1=", "spk1")):
            with self.subTest(names=names):
                lines = [row(0, "开场。"), dict(row(1, "我不同意。", 5000, 5990), review_spk=0)]
                pipe.apply_name_overrides({"lines": lines}, names)
                raw, reviewed = self.root / "raw.rttm", self.root / "reviewed.rttm"
                self.assertEqual(pipe.write_rttm(lines, raw, "sample"), 2)
                pipe.apply_transcript_reviews(lines)
                self.assertEqual(lines[-1]["spk"], 0)
                self.assertEqual(pipe.write_rttm(lines, reviewed, "sample"), 2)
                self.assertEqual(reviewed.read_bytes(), raw.read_bytes())
                self.assertEqual(reviewed.read_text(encoding="utf-8").splitlines()[-1].split()[7], expected)

    def test_added_reply_only_in_readable_transcript(self):
        lines = [dict(row(1, "开会。", 0, 800), spk_name="旧名"), row(0, "核对名单。", 2000, 6000),
                 row(0, "随后发出。", 6200, 7500)]
        reply = dict(spk=1, start_ms=4200, end_ms=4610, text="行。")
        cache = dict(lines=lines, sentences=[dict(s) for s in lines], review_lines=[reply])
        (self.root / "人声_转写用.wav").touch()
        pipe._write_json(self.root / ".av-loudness.json", {"active": False})

        def cached(wav, opts, force):
            pipe.write_cached_subtitles(cache["sentences"], opts, wav.parent, wav.stem)
            return cache

        pipe.apply_name_overrides(cache, "0=甲,1=乙")
        original = json.dumps(cache)
        for raw in (False, True):
            opts = dict(raw_transcript=raw, include_transcript=True, runtime={}, _output="sample",
                        srt=True, vtt=True, rttm=True, docx_only=True)
            with patch.object(pipe, "call_asr", cached), patch.object(pipe, "estimate_snr_db", return_value=None), \
                    patch.object(pipe, "render_docx", lambda md, out: out.touch()):
                self.assertEqual(pipe.transcribe_and_write_article(self.root, "sample", False, True, opts), "done")
            self.assertEqual(json.dumps(cache), original)
            delivered = opts["runtime"]["transcript"]["lines"]
            md = (self.root / "sample.md").read_text(encoding="utf-8")
            tracks = [(self.root / f"sample.{ext}").read_bytes() for ext in ("rttm", "srt", "vtt")]
            if not raw:
                self.assertEqual(delivered, lines[:2] + [dict(reply, spk_name="乙", language="Chinese",
                                 review_added=True, unreviewed_text="")] + lines[2:])
                self.assertIn("乙：行。", md)
                self.assertNotIn("行。", pipe.meeting_md(dict(lines=delivered), "test", drop_noise=False))
                self.assertEqual(len(tracks[0].splitlines()), len(lines))
                self.assertTrue(all("行。".encode() not in track for track in tracks))
                reviewed_tracks = tracks
            else:
                self.assertEqual(delivered, lines)
                self.assertNotIn("行。", md)
                self.assertEqual(tracks, reviewed_tracks)

    def test_added_reply_validation(self):
        lines = [row(0, "讨论中。", 0, 4000), row(1, "回答。", 5000, 6000)]
        reply = dict(spk=1, start_ms=2000, end_ms=2400, text="好")
        self.assertEqual(pipe._with_review_lines(lines, []), lines)
        for extra in (None, {}, [None], [{}], [reply, reply], [reply, dict(reply, start_ms=2100)],
                      [dict(reply, text="")], [dict(reply, text="行不行")], [dict(reply, text=None)],
                      [dict(reply, start_ms=-1)], [dict(reply, end_ms=2000)], [dict(reply, end_ms=2200.5)],
                      [dict(reply, spk=False)], [dict(reply, spk=3)], [dict(reply, spk=0)],
                      [dict(reply, start_ms=3990, end_ms=4150)],
                      [dict(reply, start_ms=4100, end_ms=4500)]):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                pipe._with_review_lines(lines, extra)
        for source in ([], lines + [row(1, "", 2200, 2500)], [dict(lines[0], review_spk=1), lines[1]]):
            with self.assertRaises(ValueError):
                pipe._with_review_lines(source, [reply])
        self.assertEqual(pipe._with_review_lines(lines, [reply])[1]["text"], "好")
        self.assertEqual(len(lines), 2)

    def test_added_reply_not_counted_in_original_score(self):
        plan = make_fixtures.short_plan([4000, 4000] + [4000, 500] * 12)
        ref = dict(speakers=plan, control=False, audio_sha256="fixture")
        lines = [dict(s, spk=int(s["spk"] == "B")) for s in plan]
        missing = next(s for s in lines if s.get("case_id") == 8)
        lines.remove(missing)
        added = {k: missing[k] for k in ("spk", "start_ms", "end_ms", "text")}
        payload = dict(lines=pipe._with_review_lines(lines, [added]), engine="Qwen3-ASR-test",
                       _runtime=dict(device="cuda:0"))
        original = baseline.score_short(ref, dict(payload, lines=lines))
        before = baseline.score_short(ref, payload, raw=True)
        # 补录行以空串记录原始文本，原始分数和逐句命中状态必须一致。
        self.assertEqual(before["cases"][7]["heard"], [""])
        self.assertEqual([c["hit"] for c in before["cases"]], [c["hit"] for c in original["cases"]])
        for key in ("cpwer", "hits", "duplicate_units", "short_recall", "mapping"):
            self.assertEqual(before[key], original[key])
        self.assertEqual((original["hits"], baseline.score_short(ref, payload)["hits"]), (11, 12))

    def test_turn_metrics_reject_missing_evidence(self):
        moved = dict(row(0, "我不同意。"), unreviewed_spk=1)
        stats = dict(modified=1, short_recovery=dict(aed_device="cuda:0", modified=1,
                     isolated=dict(text_edits=0, speaker_edits=1, speaker_devices=["cuda:0", "cuda:0"])))
        payload = dict(lines=[moved], _runtime=dict(device="cuda:0", overlap_review=stats))

        def accepted(test, enabled=True):
            with patch.object(baseline, "fails", []), contextlib.redirect_stdout(io.StringIO()):
                baseline.check_turn_review(test, enabled)
                return not baseline.fails

        self.assertTrue(accepted(payload))
        self.assertFalse(accepted(payload, False))
        self.assertFalse(accepted(dict(payload, lines=[dict(moved, unreviewed_spk=0)])))
        for field, value in (("aed_device", "cpu"), ("fallback", "MemoryError"), ("isolated", {}),
                             ("isolated", dict(speaker_edits=1, speaker_devices=["cuda:0", "cpu"]))):
            invalid = dict(stats, short_recovery=dict(stats["short_recovery"], **{field: value}))
            self.assertFalse(accepted(dict(payload, _runtime=dict(device="cuda:0", overlap_review=invalid))))

    def test_short_overlap_requires_local_timing(self):
        rows = make_fixtures.short_plan([4000, 4000] + [4000, 800] * 12)
        detect = lambda spans: baseline.detected_short_overlaps(rows, spans)
        def span(a, b):
            return dict(start_ms=a, end_ms=b)

        intervals = [span(s["start_ms"], min(s["end_ms"], rows[i-1]["end_ms"]))
                     for i, s in enumerate(rows) if "case_id" in s]
        self.assertEqual(detect(intervals), list(range(1, 13)))
        self.assertEqual(detect([span(0, rows[-2]["end_ms"])]), [])
        first = intervals[0]["start_ms"]
        self.assertEqual(detect([span(first, first + 100)] * 3), [])
        self.assertEqual(detect([span(first, first + 90), span(first + 90, first + 170)]), [1])
        for bad in (span(-1, 100), span(0, 999999), span(20, 10), span(1.5, 4)):
            with self.assertRaises(ValueError):
                detect([bad])

    def test_short_overlap_review_rejects_forged_improvements(self):
        rows = make_fixtures.short_plan([4000, 4000] + [4000, 800] * 12)
        spans = [dict(start_ms=s["start_ms"], end_ms=min(s["end_ms"], rows[i-1]["end_ms"]))
                 for i, s in enumerate(rows) if "case_id" in s]
        part = dict(spans[0], end_ms=spans[0]["start_ms"]+90)
        recovery = dict(device="cuda:0", handoffs=1, overlap_edits=1)
        runtime = dict(device="cuda:0", overlap_review=dict(short_recovery=recovery))
        accept = baseline.overlap_review_ok
        for old in (spans[1:], [part]+spans[1:]):
            valid = dict(overlaps=spans, unreviewed_overlaps=old, _runtime=runtime)
            self.assertTrue(accept(rows, valid, True))
            self.assertFalse(accept(rows, valid, False))
            self.assertFalse(accept(rows, dict(valid, unreviewed_overlaps=spans), True))
            for bad in (spans[1:], spans[:-1], spans+[spans[-1]], [dict(start_ms=1, end_ms=250)]+spans,
                        [part]+spans[1:], [dict(spans[0], start_ms=0)]+spans[1:]):
                self.assertFalse(accept(rows, dict(valid, overlaps=bad), True))
            for bad in (dict(device="cpu"), dict(handoffs=0), dict(overlap_edits=2)):
                rt = dict(runtime, overlap_review=dict(short_recovery=dict(recovery, **bad)))
                self.assertFalse(accept(rows, dict(valid, _runtime=rt), True))

    def test_short_gate_rejects_swapped_misses(self):
        rows = make_fixtures.short_plan([4000, 4000] + [4000, 800] * 12)
        labels = {"speakers": rows, "audio_sha256": "a", "control": False}
        payload = {"engine": "Qwen3-ASR-test", "_runtime": {"device": "cuda:0"}, "lines": rows}
        perfect = baseline.score_short(labels, payload)
        self.assertEqual(perfect["hits"], 12)
        self.assertEqual(perfect["short_recall"], 1)
        def miss(*ids):
            hyp = [dict(r, text="") if r.get("case_id") in ids else r for r in rows]
            return baseline.score_short(labels, dict(payload, lines=hyp))

        def accepted(before, after):
            with patch.object(baseline, "fails", []), contextlib.redirect_stdout(io.StringIO()):
                baseline.check_short_scores(perfect, before, after, True)
                return not baseline.fails

        self.assertTrue(accepted(miss(1, 4, 7), perfect))
        self.assertFalse(accepted(miss(1), miss(2)))
        self.assertFalse(accepted(miss(3), miss(3)))
        self.assertTrue(accepted(miss(1), miss(1)))
        self.assertFalse(accepted(miss(3, 6, 9, 12), miss(3, 6, 9, 12)))
        self.assertFalse(accepted(miss(1, 2, 3), miss(1, 2, 3)))
        with self.assertRaises(ValueError):
            baseline.score_short(labels, dict(payload, lines=[]))
        with self.assertRaises(ValueError):
            baseline.score_short(dict(labels, speakers=rows[:-1]), payload)

    def test_strict_short_report_needs_a_denominator(self):
        row = dict(verified=True, sha256="a", reference_sha256="b", cpwer=.1)
        for count, recall, valid in ((0, None, True), (0, 1, False), (12, None, False),
                                     (12, 0, True), (12, 1, True), (-1, 0, False)):
            results = [dict(row, short_count=count, short_recall=recall)]
            report = dict(results=results, summary=bench.aggregate(results))
            self.assertEqual(bench.valid_strict_report(report), valid)

    def test_missed_detection(self):
        ref = [row(0, "明天发货"), row(1, "月底结算", 3000, 6000)]
        val, info = bench.der_from_segments(ref, ref[:1], 0)
        if val is None:
            try:
                import pyannote.metrics.diarization  # noqa: F401
            except ModuleNotFoundError as exc:
                if exc.name not in {"pyannote", "pyannote.core", "pyannote.metrics"}:
                    raise
                self.skipTest(info["reason"])
            self.fail(f"已安装指标依赖但 DER 未计算：{info}")
        self.assertEqual((val, info["miss_s"]), (.5, 3))
        self.assertEqual(bench.der_from_segments(ref, [], 0)[0], 1)

    def test_missing_metric_is_reported(self):
        ref = self.root / "x.wav.ref.json"
        ref.write_text(json.dumps({"speakers":[row(0,"甲")]}), encoding="utf-8")
        pred = self.root / "pred.json"
        pred.write_text(json.dumps({"lines":[row(0,"甲")]}), encoding="utf-8")
        with patch.object(bench, "der_from_segments", return_value=(None, {"reason":"缺少依赖"})):
            result = bench.evaluate_one(None, ref, hyp_path=pred)
        self.assertFalse(result["verified"])
        self.assertEqual(result["cpwer"], 0)
        self.assertEqual(result["missing"]["der"], "缺少依赖")
        self.assertNotIn("der", result)

    def test_aggregate_and_missing(self):
        agg = bench.aggregate([dict(cer=0, ref_units=9, edits=0), dict(cer=1, ref_units=1, edits=1),
                               dict(error="no prediction")])
        self.assertEqual((agg["cer_mean"], agg["cer_count"], agg["failed"]), (.1, 2, 1))

    def test_fresh_run_and_verified_snapshot(self):
        media = self.root / "input x.wav"
        media.write_bytes(b"fixture")
        ref = self.root / "input x.wav.ref.json"
        ref.write_text('{"text":"文本"}', encoding="utf8")
        self.assertEqual(bench.reference_media(ref), media)
        self.assertEqual(bench.reference_media(self.root / "input x.ref.json"), media)
        (self.root / "转写结果.json").write_text('{"text":"旧结果"}', encoding="utf8")
        fresh = {"text":"文本", "_engine":"qwen", "engine":"Qwen3-ASR-1.7B",
                 "_runtime":{"asr":"inference", "device":"cuda:0"}}
        with patch.object(bench, "run_pipeline", return_value=fresh) as predict:
            self.assertEqual(bench.evaluate_one(media, ref)["cer"], 0)
            predict.assert_called_once()
        self.assertEqual(bench.evaluate_one(media, ref, run=False)["cer"], 0)
        stored = bench.prediction_path(media, bench.prediction_key(media, []))
        stored.write_text(stored.read_text(encoding="utf8").replace("文本","被替换"), encoding="utf8")
        self.assertIn("校验失败", bench.evaluate_one(media, ref, run=False)["error"])
        self.assertIn("error", bench.evaluate_one(media, ref, run=False, extra_args=["--asr-engine", "cloud"]))
        media.write_bytes(b"replaced")
        self.assertIn("error", bench.evaluate_one(media, ref, run=False))
        with patch.object(sys, "argv", ["bench", str(self.root), "--strict", "--no-run"]), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(bench.main(), 1)

    def test_engine_and_source_check(self):
        with patch.dict(os.environ, ASR_ENGINE="cloud"):
            self.assertEqual(bench.engine_args([]), ("qwen", []))
        with self.assertRaises(ValueError):
            bench.check_prediction({"_engine":"qwen", "engine":"qwen-audio-model",
                                    "_runtime":{"asr":"inference","device":"cuda:0"}}, "qwen")
        media = self.root / "test.wav"
        item = {"source": str(media), "status": "done", "runtime": {"asr": "inference", "device": "cuda:0"}}
        payload = {"success": True, "exit_code": 0, "items": [item], "gpu_check": {"device": "cuda:0"},
                   "options": {"engine": "qwen"}, "transcript": {"text": "文本", "engine": "Qwen3-ASR-1.7B"}}
        response = SimpleNamespace(returncode=0, stdout=json.dumps(payload))
        with patch.object(bench.subprocess, "run", return_value=response):
            self.assertEqual(bench.run_pipeline(media, [])["text"], "文本")
            for changes in ({"source": str(self.root / "wrong.wav")}, {"status": "failed"},
                            {"runtime": {"asr": "cache", "device": "cuda:0"}},
                            {"runtime": {"asr": "inference", "device": "cuda-disabled"}}):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    response.stdout = json.dumps(dict(payload, items=[dict(item, **changes)]))
                    bench.run_pipeline(media, [])

    def test_baseline_selection_and_generation(self):
        with patch.object(baseline, "FIXTURES", self.root):
            (self.root / "single.wav").write_bytes(b"fixture")
            self.assertTrue(baseline.ensure_fixtures(False, "single"))
            self.assertFalse(baseline.ensure_fixtures(False, "dialog"))
            (self.root / "overlap.wav").write_bytes(b"fixture")
            self.assertTrue(baseline.ensure_fixtures(False, "overlap"))
            self.assertFalse(baseline.ensure_fixtures(False, "overlap", compare=True))
            with patch("scripts.make_fixtures.check_env", return_value=(True, "")):
                for code in (0, 1):
                    proc = SimpleNamespace(returncode=code, stderr="")
                    with patch.object(baseline.subprocess, "run", return_value=proc), self.assertRaises(ValueError):
                        baseline.ensure_fixtures(True, "dialog")
            (self.root / "single.wav").write_bytes(b"")
            with self.assertRaises(ValueError):
                baseline.ensure_fixtures(False, "single")

    def test_missing_fixtures_cli(self):
        with patch.object(baseline, "FIXTURES", self.root), patch.object(baseline, "run_pipeline") as run:
            for flags, code, message in (([], 0, "SKIP"), (["--strict"], 1, "FAIL")):
                out = io.StringIO()
                with patch.object(sys, "argv", ["qa", "--no-generate", *flags]), contextlib.redirect_stdout(out):
                    self.assertEqual(baseline.main(), code)
                self.assertIn(message, out.getvalue())
                self.assertNotIn("ALL PASS", out.getvalue())
            run.assert_not_called()

    def test_tts_requires_fresh_audio(self):
        import wave
        folder = self.root / "old_d_带空格' 目录"
        folder.mkdir()
        dst = folder / "single.wav"
        dst.write_bytes(b"previous")
        text, voice = "测试'文本", "voice'1"

        def synth(cmd, *, env, **kwargs):
            self.assertNotIn(str(folder), cmd[-1])
            self.assertNotIn(text, cmd[-1])
            self.assertEqual((env["AV2M_TTS_TEXT"], env["AV2M_TTS_VOICE"], env["AV2M_TTS_RATE"]),
                             (text, voice, "-1"))
            out = Path(env["AV2M_TTS_WAV"])
            self.assertFalse(out.exists())
            if frames is not None:
                with wave.open(str(out), "wb") as wav:
                    wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    wav.writeframes(bytes(frames * 2))

        with patch.object(make_fixtures.subprocess, "run", side_effect=synth):
            for frames in (None, 0):
                with self.assertRaises(SystemExit):
                    make_fixtures.tts(text, voice, -1, dst)
                self.assertEqual(dst.read_bytes(), b"previous")
            frames = 1600
            make_fixtures.tts(text, voice, -1, dst)
            self.assertEqual(make_fixtures.dur(dst), .1)
            self.assertEqual(list(folder.iterdir()), [dst])

    def test_overlap_duration(self):
        spans = [row(0, "", 2000, 2600), row(0, "", 1000, 1700)]
        self.assertEqual(baseline.overlap_duration(spans + spans, 3000), 800)
        self.assertEqual(baseline.overlap_duration(spans + [row(0, "", 1700, 2200)], 3000), 1100)
        for start, end in ((-1, 2000), (20, 20), (2000, 1500), (2000, 3100)):
            with self.assertRaises(ValueError):
                baseline.overlap_duration([row(0, "", start, end)], 3000)

    def test_strict_compare_requires_common_finite_metrics(self):
        old = self.root / "old.json"
        ref = self.root / "x.wav.ref.json"
        ref.write_text('{"text":"参考"}', encoding="utf-8")
        sample = dict(verified=True, sha256="a", reference_sha256="b")
        args = ["bench", str(ref), "--strict", "--compare", str(old)]
        with patch.object(bench, "evaluate_one", return_value=dict(sample, cer=0.1)), \
                patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            for metric, value, code in (("cer", .1, 0), ("der", .1, 1), ("cer", float("nan"), 1)):
                report = {"summary": {metric + "_mean": value}, "results": [{**sample, metric: value}]}
                old.write_text(json.dumps(report), encoding="utf-8")
                self.assertEqual(bench.main(), code)
            for changes in ({"cer": float("nan")}, {"cer": .8}, {"verified": "false"},
                            {"der_detail": {}, "der": None}, {"reference_sha256": ""}):
                row = dict(sample, cer=.1)
                row.update(changes)
                old.write_text(json.dumps({"summary": {"cer_mean": .1}, "results": [row]}), encoding="utf-8")
                with self.subTest(changes=changes):
                    self.assertEqual(bench.main(), 1)

    def test_comparable_reports(self):
        def report(audio, ref):
            row = {"sha256":audio, "reference_sha256":ref, "cer":0}
            return {"results":[row], "summary":{"cer_mean":0}}
        original = report("input","transcript")
        self.assertEqual(bench.compare(original, original)[0]["delta"], 0)
        for other in (report("other","transcript"),report("input","corrected")):
            with self.assertRaises(ValueError):
                bench.compare(original,other)

    def test_ambiguous_media(self):
        bare = self.root / "sample.ref.json"
        for suffix in (".wav", ".mp3"):
            (self.root / ("sample"+suffix)).touch()
        self.assertIsNone(bench.reference_media(bare))
        self.assertEqual(bench.reference_media(self.root / "sample.mp3.ref.json"),
                         self.root / "sample.mp3")


class Batch(LocalCases):
    def test_exact_selection(self):
        first, second = self.root / "甲.wav", self.root / "乙.wav"
        for path in (first, second, self.root / "未选.wav"):
            path.touch()
        with patch.object(meeting_launcher.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run:
            self.assertEqual(meeting_launcher.main([first, second, first]), 0)
            self.assertEqual(run.call_count, 1)
            args = run.call_args.args[0]
            self.assertEqual(args[2:5], [str(first), "--also-file", str(second)])
            self.assertNotIn(str(self.root / "未选.wav"), args)

    def test_bad_first_file_continues(self):
        good = self.root / "valid.wav"
        good.touch()
        argv = ["pipe", str(self.root / "missing.wav"), "--also-file", str(good), "--meeting",
                "--docx-only", "--diarize-engine", "campp", "--no-separate", "--asr-engine", "qwen"]
        with patch.dict(os.environ, AV2M_REQUIRE_GPU="0"), patch.object(sys, "argv", argv), \
                patch("docx_delivery.deliver", return_value=[self.root/"稿件.docx"]) as deliver, \
                patch.object(pipe, "warn_low_vram"):
            self.assertEqual(pipe.main(), 1)
            deliver.assert_called_once()


class Overlap(unittest.TestCase):
    def setUp(self):
        self.phrase = "今天讨论采购材料的交付安排"
        self.lines = [row(0, self.phrase+"。"), row(1, self.phrase[:4]+"，"+self.phrase[4:]+"。")]
        self.align = {i:dict(tokens=list(self.phrase), ts=[[j*150, j*150+140] for j in range(len(self.phrase))])
                      for i in range(2)}
        self.intervals = [(0, 3000)]

    def test_mapping_and_chunk_boundary(self):
        turn = SimpleNamespace(start=0, end=1)
        track = SimpleNamespace(itertracks=lambda **kwargs:[(turn, None, "s")])
        dia = SimpleNamespace(exclusive_speaker_diarization=track)
        self.assertEqual(exclusive_chunk(dia, {"s":"G0"}, 900, 1100), [(1100, 1900, "G0")])
        self.assertEqual(exclusive_chunk(None, {}, 0, 0), [])

    def test_votes_and_alignment(self):
        self.assertEqual(candidates(self.lines, self.intervals), [0,1])
        self.assertFalse(review(self.lines, self.intervals, [(0,3000,0)], self.align))
        self.lines.extend([row(0,"准时到场。",4000,5500),row(1,"联系供应商。",7000,9000)])
        self.assertEqual(review(self.lines,self.intervals,[(0,3000,0)],self.align), {1:""})
        self.assertEqual(review(self.lines,self.intervals,[(0,3000,1)],self.align), {0:""})
        self.assertFalse(review(self.lines,self.intervals,[(0,800,0),(800,3000,1)],self.align))
        self.assertFalse(review(self.lines,[],[(0,3000,0)],self.align))
        self.assertFalse(review(self.lines,self.intervals,[(0,3000,0)],{}))
        self.align[0]["ts"][3] = [300,500]
        self.assertFalse(review(self.lines,self.intervals,[(0,3000,0)],self.align))

    def test_overlap_with_short_reply(self):
        # 有独立发言证据时才能去除整条串音。短插话和反对意见不能随之消失。
        ref = [self.lines[0], row(1, "暂缓", 590, 990), row(1, "我反对。", 1000, 1600)]
        lines = ref[:1] + [self.lines[1]] + ref[1:]
        edits = review(lines, self.intervals, [(0,3000,0)], self.align)
        self.assertEqual(edits, {1:""})
        output = [dict(r, text=edits.get(i,r["text"])) for i,r in enumerate(lines)]
        before, after = [bench.overlap_metrics(ref, rows) for rows in (lines, output)]
        self.assertEqual((before["short_recall"],after["short_recall"]), (1,1))
        self.assertGreater(before["duplicate_units"], after["duplicate_units"])
        self.assertGreater(before["cpwer"], after["cpwer"])
        self.assertEqual(after["cpwer"], 0)

    def test_shared_word_intervals(self):
        basic = [[k*500, k*500+300] for k in range(5)]
        for drift, count, wanted in [(180,1,True),(180,2,False),(260,1,False)]:
            shifted = [[s+drift,e+drift] for s,e in basic[:count]] + basic[count:]
            self.assertEqual(_coincident(basic,shifted),wanted)
        self.assertFalse(_coincident([[0,100]],[[100,180]]))

    def test_protect_short_and_objections(self):
        for phrase in ("我反对今天讨论的采购安排", "绝对不行", "否决本次材料采购计划"):
            lines = [row(i,phrase) for i in range(2)] + [row(1,"好。",3500,4000)]
            stamps = {i:dict(tokens=list(phrase), ts=self.align[i]["ts"][:len(phrase)]) for i in range(2)}
            self.assertFalse(review(lines,self.intervals,[(0,3000,0)],stamps))
        ref = [row(0,self.phrase), row(1,"不行", 500,900)]
        self.assertEqual(bench.overlap_metrics(ref,ref)["short_recall"],1)
        self.assertEqual(bench.overlap_metrics(ref,ref[:1])["short_recall"],0)


if __name__ == "__main__":
    unittest.main()
