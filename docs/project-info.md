# 项目说明

## 架构

音视频 → 转写文稿 / 结构化总结的单进程管线，所有环节在一个脚本内串行编排，重度计算下沉到子进程。

- `av_to_transcript_and_minutes.py`：主入口。负责拆轨（ffmpeg）、人声分离（demucs）、调用转写引擎、组稿与 docx 排版。
- `skills/funasr-transcribe/scripts/qwen_asr.py`：转写引擎。四选一：`qwen`（本地 Qwen3-ASR）、`aed`（本地 FireRedASR2-AED）、`cloud`（阿里云百炼）、`auto`（按语言路由）。
- 纪要提炼技能：**独立仓库** `github.com/QIUZHI27/meeting-notes-expert`，含六节常规纪要模板与 `validate_minutes.py` 结构校验器。本仓不携带副本，按 `MEETING_SKILL_DIR` → `~/.agents/skills` → `~/.claude/skills` 依次定位，未安装时降级。

**说话人分离取决于识别引擎。** 本地识别可用 CAM++ 或 pyannote。云端默认的 Filetrans 直接返回句级时间戳和可选的说话人标签。手动选择 Understanding 后，云端逐段区分说话人，本地 CAM++ 按声纹关联跨段编号。编号不能用来推算实际参会人数。

### 云端转写（v2.23.0）

主管线传入 `--asr-engine cloud`，配置 `DASHSCOPE_API_KEY`。`--cloud-model auto` 和 `--cloud-model filetrans` 均使用 `qwen-audio-3.1-asr-flash-filetrans`，整份录音只提交给指定模型。Filetrans 失败后不自动切换模型，重提任务前先核对原任务状态，避免重复计费。

- **本地录音**　配置 `OSS_ACCESS_KEY_ID`、`OSS_ACCESS_KEY_SECRET`、`OSS_ENDPOINT` 和 `OSS_BUCKET`。引擎将音频上传为 OSS 私有临时对象，生成签名链接供百炼读取，轮询异步任务并下载转写结果。任务结束后自动清理本次上传的对象。
- **已有链接**　主管线追加 `--cloud-url "<音频链接>"`，由 Filetrans 直接读取 HTTP(S) 地址，跳过上传。仅用于单文件，不能同时监视目录或分声道。需要区分说话人时，链接须指向单声道录音。
- **手动切换**　`--cloud-model understanding` 直接上传音频并自动分段，保留原有的 `--asr-extra "--cloud-model understanding"` 用法。`--cloud-model omni` 可选用纯文本转写。MCP 的 `transcribe_start` 可在 `options` 中指定 `asr_engine` 和 `cloud_model`。

## 目标

把会议录像、访谈录音、课程视频转成可直接使用的文本底稿，再由会话内 AI 提炼成结构化总结。管线不负责总结本身，只负责产出带时间戳与说话人标签的「会议原文」。

## 模块表

| 模块 | 职责 | 云端依赖 |
|---|---|---|
| 拆轨 / 分离 | ffmpeg 拆音视频、demucs 分人声 | 全本地 |
| 识别（cloud） | 百炼 Filetrans、Understanding、Omni | 需 `DASHSCOPE_API_KEY`，Filetrans 转写本地文件还需 OSS |
| 说话人分离 | 本地 CAM++ 或 pyannote，云端 Filetrans 或 Understanding | 取决于识别模式 |
| 后处理 | 繁转简、专名纠错、ITN、字幕 | 全本地 |
| 排版 | 内置 python-docx，Agent 按内容组织附稿 | 全本地 |
| 纪要提炼 | meeting-notes-expert 模板 + 校验器 | 会话内 AI |
| 运行清单 | `manifest.json`：每素材参数/耗时/状态/产物 | 全本地 |
| 说话人泳道图 | `tools/speaker_timeline.py` | 全本地 |
| 跨会议检索 | `tools/meeting_index.py`（SQLite FTS5） | 全本地 |
| MCP 工具服务 | `tools/mcp_server.py`（job 语义） | 全本地 |

## 常驻转写进程（v2.6）

改造前每个素材起一个 `qwen_asr.py` 子进程，进程内重新加载主引擎；批量 N 个素材即 N 次加载。
v2.6 起主管线拉起一个常驻子进程（`qwen_asr.py --worker`），用 stdin/stdout 传 JSON 任务，
模型在进程内按 `(引擎, device)` 缓存，第一份素材加载一次之后复用。

实测：本地 Qwen3-ASR 批量两份素材，首次加载 2 秒，第二份加载耗时 0 秒且返回同一模型对象。

三条边界，改动时不要破坏：
- worker 的 stdout 是协议通道，日志必须走 stderr；混入日志会解析失败。
- 单任务的 `SystemExit` 必须转成该项失败，不能中断整批（一份坏素材不该让其余作废）。
- worker 不可用（启动失败、进程退出、协议不符）时，`call_asr` 回退到逐文件子进程，
  最坏情形与改造前等价。`--verbose` 强制走逐文件，因为要实时看子进程输出。

## 机器可读产物

| 产物 | 生成方式 | 用途 |
|---|---|---|
| `manifest.json` | 每次批量运行自动写 | 报表、索引、MCP 查询；只列实际存在的产物 |
| `纪要*.json` | `tools/minutes_quality.py --export`，或出稿时同目录有纪要则自动触发 | 待办表、决策列表、各节文本，供任务同步与检索 |
| `*.rttm` | `--rttm` | 标准说话人日志，外部复核工具直读 |
| `时间轴.html` | `tools/speaker_timeline.py` | 说话人泳道图 |

## 纪要质量闭环（2026-11-18）

纪要不是管线产物（由会话内 AI 按 `meeting-notes-expert` 模板写），但上下游需要它可被程序消费、
可被机械核验。两个工具补上了这段：

| 工具 | 作用 | 是否阻断 |
|---|---|---|
| `tools/minutes_quality.py` | 结构化导出（基本信息/各节/待办/决策）+ 跑技能自带校验器 | 否，FAIL 只打印 |
| `tools/minutes_eval.py` | 质量评测门禁：编造数字、数字溯源率、责任人溯源率、必填节齐全度 | `--gate` 时非零退出 |

管线在出稿收尾自动调用 `minutes_quality.py`：同目录存在 `会议纪要-<stem>.md/.docx` 时导出 JSON
并校验。触发条件是「有纪要」而不是「转写成功」，因为纪要往往在转写之后才写出——重跑一次即可补上。

`minutes_eval.py` 只做能机械判定的指标。语义忠实度、无依据量化、说话人张冠李戴三类
必须读语义，机械判定会把同义改写误判成编造，故明确列入报告的 `unjudged` 字段，不参与门禁。
指标口径里有一处易踩的坑：转写稿常用中文数字（「十五六块」），纪要会整理成阿拉伯数字
（「16 元」），只比对阿拉伯数字会把忠实整理判成编造（2026-11-18 实测误报），
故 `_cn_numbers` 会把中文数字展开成候选值一并比对。

## 说话人改名（2026-11-18 起）

`--names` 不再进缓存键。它只改 `lines` 的显示名，不参与识别，计入键会让「换个称呼」触发
整套重转（实测 23 分钟素材多烧 148 秒）。命中缓存后由 `apply_name_overrides` 按当前
`spk` 下标覆盖 `spk_name`。

配套改动：引擎侧把声纹库识别出的身份存进独立字段 `spk_db_name`，`spk_name` 只反映用户指定名。
两者混用一个字段时，「先加名字、后去掉」会连声纹库认出的那个人一起丢掉。旧缓存没有
`spk_db_name` 时按原值保留，不重转。

## MCP 工具面

`tools/mcp_server.py` 暴露 8 个工具：`transcribe_start/status/result/cancel/list`、
`search_meetings`、`index_meetings`、`render_timeline`。

job 状态落 `~/.av2m/jobs/<job_id>/job.json`（可用 `AV2M_JOBS` 覆盖），进程重启后仍可查。
幂等键 = 输入内容哈希 + 参数哈希，同一份文件同一份参数重复提交直接复用。

参数只接受白名单（`_ALLOWED_OPTIONS`）：拼错的键直接拒，不静默忽略——
静默忽略比报错更危险，agent 会以为生效了。

## 跨会议检索

`tools/meeting_index.py`，索引落 `~/.av2m/meetings.db`（可用 `AV2M_INDEX` 覆盖）。

分词器用 **trigram** 而不是 unicode61：中文没有词边界，unicode61 会把整句当一个大 token，
「销售数据」这类子串查询永远命中不了；trigram 按三字滑窗建索引，任意长度 ≥3 的中文子串都能匹配。
两字及以下的词 trigram 覆盖不到，退到 LIKE 子串扫描（会议量级可接受）。

先用 FTS5 而不是向量库的理由：会议检索的典型查询是专名、人名、项目名，关键词命中率高、
结果可解释、零额外依赖。向量检索等有真实查询日志再评估。

## 调研导航

- 同类项目与模型格局（第一轮，v2.5 前）：`docs/landscape-2026-11.md`
- 优化路线与优先级（v2.6 依据）：`docs/optimization-roadmap-2026-11.md`
- 第二轮复核（v2.6 后，含调研论断对账与新增否决项）：`docs/landscape-2026-11-r2.md`
- 云端引擎入口见 `skills/funasr-transcribe/scripts/qwen_asr.py` 中的 `CLOUD_MODELS` 和 `run_cloud_filetrans`。
- 本地分人见同文件的 `run_vad` 和 CAM++ 聚类，Understanding 的跨段匹配见 `join_understanding_speakers`。
- 纪要模板与校验规则：独立仓库 `github.com/QIUZHI27/meeting-notes-expert` 的 `SKILL.md` 与
  `references/minutes-schema.json`（用户级安装于 `~/.agents/skills/meeting-notes-expert`）
- 第三轮调研（纪要质量闭环）：`docs/landscape-2026-11-r3.md`
- 第四轮调研（输出范式字段层）：`docs/landscape-2026-11-r4.md`
- 第五轮调研（agent 调用面）：`docs/landscape-2026-11-r5.md`

## 参考资源

- 阿里云百炼 [Filetrans 异步转写](https://help.aliyun.com/zh/model-studio/qwen-audio-asr-filetrans-http-api)和 [Understanding 音频理解](https://help.aliyun.com/zh/model-studio/audio-understanding)
- README 的[云端识别](../README.md#可选的云端识别)说明依赖、临时文件和模型选择。

## 本机约定

- 设置 `ASR_ENGINE=cloud` 可默认使用云端，命令行显式传参优先。密钥和签名链接不得写入版本库。
- 依赖装在项目内 `.venv`（Python 3.12，uv 管理），不入库。
- 仓库代码默认值保持离线 `qwen`，不改公开默认行为。
- 本地会议转写的 `--diarize-engine auto` 优先使用 pyannote，未安装时回退到 CAM++ 并提示。
- 本机未装 demucs：含背景音的素材需先 `pip install demucs`，纯人声素材加 `--no-separate` 绕开。
- 本地推理走 GPU：`.venv` 装 torch 2.14.1+cu130，RTX 4060 8GB，`--device` 未显式指定时自动选 `cuda:0`。官方 CUDA 索引没有 2.15 版本，升级 torch 前先查 `download.pytorch.org/whl/cu130/torch/` 的实际可用版本。
- AED 引擎已可用：FireRedASR2S 代码仓在 `~/.local/fire-red-asr2s`，模型在 `~/.cache/modelscope/models/xukaituo--FireRedASR2-AED`。其字级时间戳走 `torchaudio.functional.forced_align`，需要 CUDA 版 torchaudio（当前 2.11.0+cu130）；CPU 版 torchaudio 会让该算子报错并被裸 `except:` 吞掉，时间戳静默退化为 None。
- Qwen3-ASR 主模型已下载（`.cache/modelscope/models/Qwen--Qwen3-ASR-1.7B-hf`，3.9GB），demucs 4.1.0 已装。

## 8GB 显存实测边界（2026-11-12）

各组件单独加载与推理峰值，均为 RTX 4060 8GB 实测：

| 组合 | 峰值显存 | 说明 |
|---|---|---|
| demucs 分离（30 秒 / 5 分钟） | 1.6 GB | 固定窗口分块，显存不随时长增长 |
| AED + ct-punc + fsmn-vad + cam++ | 3.27 GB | AED 路线全组件驻留 |
| Qwen3-ASR 加载 / 推理 | 3.80 / 3.87 GB | bf16 权重 |
| Qwen3-ASR + emotion2vec（8.5 秒素材） | 4.56 GB | |
| 完整管线 Qwen + Demucs + campp（5 分钟，不开情绪） | 4.90 GB | 安全 |
| 完整管线 Qwen + Demucs + campp + 情绪（5 分钟） | 7.72 GB | 接近上限，仅剩 0.28GB |
| 完整管线 AED + campp + 情绪（5 分钟） | 7.71 GB | 同上，峰值由情绪模型主导 |
| pyannote 分离（30 秒 / 5 分钟真实语音） | 1.59 GB | 固定窗口处理，显存不随时长增长 |
| 完整管线 pyannote + Qwen + Demucs（30 秒） | 6.15 GB | |

**唯一的硬边界是 emotion2vec**：它整段推理不分段，显存随时长线性上涨。10 分钟音频单独跑情绪就 OOM（要分配 3.66GB）。长素材开 `--emotion` 会失败并跳过情绪标注，转写本身不受影响（已改为输出明确的显存不足提示）。8GB 卡上 `--emotion` 的安全区间约在 5 分钟以内。

**除情绪外的其余能力都能吃下**：识别（Qwen/AED/cloud 三引擎）、说话人分离（campp）、人声分离（demucs）、字幕（srt/vtt）、RTTM、发言概览、ITN、专名纠错、声纹库全部可用。

**仍未装**：无。`pyannote.audio` 4.0.7 与 `pypinyin` 0.55.0 已补齐，上游全部本地能力可用。

### 长素材批量识别的 OOM：置信度计算是真正的峰值（2026-12-05）

上表的单块峰值不随批数量变化，但 `transcribe_batch` 的**置信度计算**会。111 分钟、1013 个发言块的素材实测在识别第 3 批后 OOM：

```
torch.stack([torch.log_softmax(sc.float(), -1) for sc in gen.scores])   # 每个生成步一份完整词汇分布
```

每批 8 块，批内被 padding 到最长块（`--max-unit` 默认 60000ms，约 100 token/块），
8 × 100 × 151936 词表 × 4B ≈ **4.9 GB**，叠在 3.4 GB 权重上必然超 8 GB。

**`--batch-size` 调小无效**：Qwen 分支写死 `bs = max(args.batch_size, 8)`，传 1 也按 8 跑。

**可行的本地绕法**：`--asr-extra "--max-unit 20000"`，把单块上限压到 20 秒，steps 减半、峰值大幅下降。8 分钟样本验证通过两次，无 OOM。注意 `--max-unit` 不在主管线白名单，直接传会报 unrecognized arguments，必须走 `--asr-extra` 透传。代价是发言块被切得更碎，成稿可读性下降。

**长录音的云端选项**　仅在材料允许上传时使用 `--asr-engine cloud`。Filetrans 由云端整份识别并区分说话人，省去加载本地 ASR 大模型的显存开销。

**已加自动防护（2026-12-05）**：`qwen_transcribe_oom_safe` 捕获 OOM 后把批拆半重试，深度上限 3 层；单块仍装不下时抛可读错误并给出两条建议（改云端 / 压 `--max-unit`）。与 AED 的差异在信号——AED 内部吞异常、OOM 表现为整批空文本，Qwen 直接抛异常，所以 Qwen 侧抓异常而非判空。非 OOM 的 `RuntimeError` 原样抛回，不被误判。

**云端转写时的本地资源**　人声分离仍可能使用 GPU。Filetrans 的说话人标签由云端返回，无需本地 pyannote。Understanding 的跨段声纹匹配会使用本地 CAM++。

## torchcodec 冲突的规避方式

装 `pyannote.audio` 会带入 `torchcodec`，而 torchcodec 与静态 FFmpeg 不兼容。README 原方案是装完卸掉 torchcodec，但实测发现**不卸也能跑**，前提是代码绕开它的解码路径：

- `run_pyannote` 用 soundfile 预载波形，本来就不碰 torchcodec。
- Qwen3-ASR 的 `transcribe_batch` 原先传文件路径给 `processor.apply_transcription_request`，processor 内部会用 torchcodec 解码，触发 `libtorchcodec_core*.dll` 加载失败。已改为先用 soundfile 读成 numpy 波形（多声道混单声道、必要时重采样到 16k）再传入，绕开解码路径。
- 实测改后 pyannote 链路完整跑通，产物与 campp 一致。

若仍遇到 torchcodec 相关报错，可执行 `pip uninstall torchcodec` 彻底移除（管线不依赖它）。

## 上游同步口径（2026-11-12 起）

- 同步远端时只取代码与文档，平台专属文件不入库。
- `tools/word_layout.py` 负责原文和附稿的本地 Word 排版，`tools/docx_delivery.py` 只发布本次指定的成稿。
- `memory/agent-log.md` 为本机档案，每次合并保留本侧内容，吸收上游教训与质量基线条款，不整篇替换。

## 质量基线（随 v2.5 引入）

- `tests/test_quality_baseline.py`：缺素材时自动调 `scripts/make_fixtures.py` 生成到 `.tmp/fixtures/`
- `benchmark_quality.py --selftest`：只验 CER/编辑距离与 cpWER，DER 需 pyannote.metrics
- 门槛 DER ≤ 0.25、CER ≤ 0.30；改识别相关参数后重跑对比

