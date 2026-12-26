#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_cache_fingerprint.py — 转写缓存指纹的单元测试（不起 GPU、不跑模型）

覆盖两个曾经会静默出错的行为：
  1) 同一目录人声.wav 被替换后，配置维度全没变 → 旧版本会把旧文本当新素材结果；
  2) 旧缓存缺 _source_fp 字段 → 升级后应兼容补写，不强制全量重转。

跑法：python skills/funasr-transcribe/scripts/test_cache_fingerprint.py
"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def _find_main() -> Path:
    """主脚本位置随部署形态不同：仓库里在上溯 3 层的根目录，技能副本里与本文件同目录"""
    local = HERE / "av_to_transcript_and_minutes.py"
    if local.is_file() or HERE.parent.parent.name != "skills":
        return local
    return HERE.parent.parent.parent / local.name


MAIN = _find_main()

fails = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'} {name}" + (f"  {detail}" if not cond else ""))
    if not cond:
        fails.append(name)


def load_main():
    spec = importlib.util.spec_from_file_location("avmain", MAIN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # 顶层只有定义与常量，无副作用
    return mod


def main() -> int:
    fails.clear()
    if not MAIN.is_file():
        print(f"找不到主脚本：{MAIN}")
        return 2
    mod = load_main()
    check("导入当前副本所在管线", mod.SCRIPT_DIR == MAIN.parent, mod.SCRIPT_DIR)

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        vocals = work / "人声_转写用.wav"
        # 造两个内容不同的「音频」（不必是真 wav：指纹只读字节）
        vocals.write_bytes(b"A" * 3_000_000)
        fp1 = mod.audio_fingerprint(vocals)
        check("指纹非空", bool(fp1), "指纹为空")

        vocals.write_bytes(b"A" * 3_000_000)
        check("同内容同指纹", mod.audio_fingerprint(vocals) == fp1)

        vocals.write_bytes(b"B" * 3_000_000)
        fp2 = mod.audio_fingerprint(vocals)
        check("内容变化则指纹变化", fp2 != fp1, f"{fp1} vs {fp2}")

        # 指纹必须能反映尾部变化（只哈希头部会漏掉尾部换素材的场景）
        vocals.write_bytes(b"B" * 2_999_999 + b"C")
        check("尾部变化也改变指纹", mod.audio_fingerprint(vocals) != fp2)

        # 只替换识别进程，实际执行缓存读取、旧版补写、源变更重转和再次命中。
        cache = work / "转写结果.json"
        old = {"lines": [{"text": "旧"}]}
        new = {"lines": [{"text": "新"}]}
        cache.write_text(json.dumps(old), encoding="utf-8")
        before = mod.audio_fingerprint(vocals)

        def infer(cmd, **kwargs):
            Path(cmd[2]).with_suffix(".json").write_text(json.dumps(new), encoding="utf-8")

        with patch.object(mod, "run_child", side_effect=infer) as child, \
                patch.object(mod, "asr_worker", side_effect=AssertionError("不应启动常驻识别")):
            opts = {"verbose": True}
            hit = mod.call_asr(vocals, opts)
            check("旧缓存免重转并补写指纹", child.call_count == 0
                  and hit == mod._read_json(cache) == dict(old, _source_fp=before), hit)
            vocals.write_bytes(b"B" * 3_000_000)
            fresh = mod.call_asr(vocals, opts)
            check("指纹不符只重转一次并更新缓存", child.call_count == 1
                  and fresh == mod._read_json(cache) == dict(new, _source_fp=fp2), fresh)
            again = mod.call_asr(vocals, opts)
            check("相同素材复用新缓存", again == fresh and child.call_count == 1, again)

    # ---- 平铺清理不得毁掉唯一成果 ----
    # 曾实测：未装 article-format 时 render_docx 返回 False，调用方仍走 flatten_outputs，
    # 该函数只搬 docx/srt 后无条件 rmtree，把本次唯一的 md 成稿连目录一起删掉。
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        stem_dir = work / "separated_out" / "录音"
        stem_dir.mkdir(parents=True)
        md = stem_dir / "转写文稿-录音.md"
        md.write_text("# 转写文稿\n\n内容\n", encoding="utf-8")
        media = work / "录音.mp3"
        media.write_bytes(b"x")
        mod.flatten_outputs(stem_dir, media, "转写文稿-录音")
        check("无 docx/srt 时保留 md", md.is_file(), "md 被删")
        check("无 docx/srt 时保留工作目录", stem_dir.is_dir(), "目录被 rmtree")

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        stem_dir = work / "separated_out" / "录音"
        stem_dir.mkdir(parents=True)
        (stem_dir / "转写文稿-录音.md").write_text("# x\n", encoding="utf-8")
        (stem_dir / "转写文稿-录音.docx").write_bytes(b"PK")
        media = work / "录音.mp3"
        media.write_bytes(b"x")
        mod.flatten_outputs(stem_dir, media, "转写文稿-录音")
        check("有成稿时 docx 搬到素材目录",
              (work / "转写文稿-录音.docx").is_file(), "docx 未搬出")
        check("平铺后保留工作底稿", (stem_dir / "转写文稿-录音.md").read_text(encoding="utf8") == "# x\n")

    # ---- 目录扫描必须排除输出目录 ----
    # 默认输出落在 <输入>/separated_out，其拆轨产物同为 MEDIA_EXTS；不排除的话
    # 第二次运行会把它们当新素材再跑一遍 Demucs。
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "separated_out" / "录音").mkdir(parents=True)
        nested = root / "separated_out" / "录音" / "完整音轨.m4a"
        nested.write_bytes(b"x")
        src_media = root / "录音.mp3"
        src_media.write_bytes(b"x")
        out_root = (root / "separated_out").resolve()
        check("输出目录内文件判为输出", mod._is_under(nested, out_root))
        check("源素材不判为输出", not mod._is_under(src_media, out_root))
        check("同前缀的相邻目录不判为输出", not mod._is_under(root / "separated_out_old" / "录音.mp3", out_root))

    # ---- 缓存读写健壮性 ----
    # 写缓存中途被杀会留半截 json；旧实现 json.loads 直接抛，这份素材此后只能 --force。
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        good = work / "转写结果.json"
        mod._write_json(good, {"lines": [{"text": "新"}]})
        check("原子写可读回", mod._read_json(good) == {"lines": [{"text": "新"}]})
        check("原子写不留随机临时文件", set(work.iterdir()) == {good})
        with patch.object(mod.state.os, "replace", side_effect=OSError("模拟替换失败")):
            try:
                mod._write_json(good, {"lines": []})
            except OSError as exc:
                check("替换失败保留旧文件且清理临时文件", str(exc) == "模拟替换失败"
                      and mod._read_json(good) == {"lines": [{"text": "新"}]}
                      and set(work.iterdir()) == {good}, exc)
            else:
                check("替换失败必须上报", False)

        broken = work / "坏缓存.json"
        broken.write_text('{"lines": [', encoding="utf-8")
        check("损坏缓存读作未命中", mod._read_json(broken) is None, "应返回 None")
        check("缺失文件读作未命中", mod._read_json(work / "不存在.json") is None)

    # ---- 声道分轨的人名映射 ----
    # 分轨模式下子进程内说话人恒为 0，两路都会拿到 names[0]；人名必须按声道号取。
    check("names 解析", mod._parse_names("0=张三,1=李四") == {0: "张三", 1: "李四"})
    check("names 容忍空格", mod._parse_names("1 = 李四") == {1: "李四"})
    check("names 空值", mod._parse_names("") == {})
    check("names 跳过非法项", mod._parse_names("坏项,2=王五") == {2: "王五"})

    # ---- 改名不重转（2026-11-18）----
    # names 曾参与缓存键，换称呼即整套重转（实测 23 分钟素材多烧 148 秒）。
    # 现在 names 只走渲染层覆盖，键必须与 names 无关。
    key_no_names = mod.asr_cache_name(threshold=0.75, diarize_engine="pyannote",
                                      hotwords=None, names=None, engine="cloud")
    key_with_names = mod.asr_cache_name(threshold=0.75, diarize_engine="pyannote",
                                        hotwords=None, names="0=张三,1=李四",
                                        engine="cloud")
    check("names 不进缓存键", key_no_names == key_with_names,
          f"{key_no_names} vs {key_with_names}")
    # 但真正影响识别文本的维度仍必须变键，否则会拿旧引擎结果冒充新结果
    check("引擎仍进缓存键",
          key_no_names != mod.asr_cache_name(threshold=0.75, diarize_engine="pyannote",
                                             hotwords=None, names=None, engine="aed"))
    check("热词仍进缓存键",
          key_no_names != mod.asr_cache_name(threshold=0.75, diarize_engine="pyannote",
                                             hotwords="胚布,库龄", names=None,
                                             engine="cloud"))
    check("阈值仍进缓存键",
          key_no_names != mod.asr_cache_name(threshold=0.6, diarize_engine="pyannote",
                                             hotwords=None, names=None, engine="cloud"))

    # 覆盖行为：给了 names 按 spk 下标覆盖，没给的保留声纹库身份
    payload = {"lines": [
        {"spk": 0, "spk_name": "旧名0", "spk_db_name": "库认出A", "text": "甲"},
        {"spk": 1, "spk_name": "旧名1", "spk_db_name": None, "text": "乙"},
    ]}
    mod.apply_name_overrides(payload, "0=张三")
    check("改名只覆盖指定说话人", payload["lines"][0]["spk_name"] == "张三",
          payload["lines"][0]["spk_name"])
    check("未指定的说话人保持原值", payload["lines"][1]["spk_name"] == "旧名1",
          payload["lines"][1]["spk_name"])
    check("改名不动文本", payload["lines"][0]["text"] == "甲")

    # 去掉 names 后要能还原声纹库身份，而不是停在「张三」
    mod.apply_name_overrides(payload, None)
    check("去掉 names 还原声纹身份", payload["lines"][0]["spk_name"] == "库认出A",
          payload["lines"][0]["spk_name"])
    check("无声纹身份时保留缓存值", payload["lines"][1]["spk_name"] == "旧名1")

    # 空串表示显式去名，回落到编号显示（渲染层按 spk 兜底）
    payload2 = {"lines": [{"spk": 0, "spk_name": "张三", "text": "甲"}]}
    mod.apply_name_overrides(payload2, "0=")
    check("空串去名", payload2["lines"][0]["spk_name"] is None,
          str(payload2["lines"][0]["spk_name"]))

    # 旧缓存没有 spk_db_name 字段时不得抛错
    payload3 = {"lines": [{"spk": 0, "spk_name": "张三", "text": "甲"}]}
    try:
        mod.apply_name_overrides(payload3, None)
        check("旧缓存缺 spk_db_name 保留已有姓名", payload3["lines"][0]["spk_name"] == "张三")
    except Exception as e:
        check("旧缓存缺 spk_db_name 不报错", False, repr(e))

    print("SELFTEST", "PASS" if not fails else f"FAIL（{len(fails)} 项）")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
