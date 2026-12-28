# Av-To-Transcript-And-Minutes

把录音和视频转成带时间戳、说话人标签的 Word 原文。支持批量转写、断点续跑、SRT / VTT 字幕、跨会议检索和 MCP 工具调用。

**v2.23.0** · Python 3.10+ · FFmpeg · [MIT 许可](LICENSE) · [转写技能](skills/funasr-transcribe/SKILL.md) · [纪要技能](https://github.com/QIUZHI27/meeting-notes-expert)

[快速开始](#快速开始) · [从原文到纪要](#从原文到纪要) · [常用参数](#常用参数) · [输出文件](#输出文件) · [工具与检索](#工具与检索) · [接入 MCP 客户端](#接入-mcp-客户端) · [验证与质量基线](#验证与质量基线)

| 你需要的结果 | 选择入口 | 得到什么 |
| --- | --- | --- |
| 会议原文 | Windows 双击 `会议转写.cmd`，或使用 `--meeting --docx-only` | 带时间戳和说话人标签的 DOCX，重名另存 |
| 保留底稿，后续改名、校对或补字幕 | 使用 `--meeting`，按需加 `--srt`、`--vtt` 或 `--rttm` | Markdown、Word、转写缓存、运行清单和所选附加文件 |
| 会议纪要或总结 | 将原文交给 AI 助手，用 [meeting-notes-expert](https://github.com/QIUZHI27/meeting-notes-expert) 提炼并审阅 | 六节会议纪要和待办表，或按主题整理的总结稿 |

**本版更新**　v2.23.0 的[云端识别](#可选的云端识别)默认使用 Filetrans。本地录音通过 OSS 临时签名链接转写，任务结束后自动清理临时对象。已有可用链接时可跳过上传。Understanding 改为手动选择，避免失败后自动切换模型产生重复费用。本地离线识别和 Windows 双击入口的默认引擎不变。

v2.20.0 接入 `meeting-notes-expert` v1.29.0 的办公规范第二版。常规纪要和「格式 2」使用同一版式。技能查找优先使用 `MEETING_SKILL_DIR`，默认使用 `~/.agents/skills/`。已有原文或纪要底稿时，可直接[生成 Word 并校验](#从原文到纪要)，无需重新识别。

## 快速开始

### 安装环境

需要 Git、uv 和可从命令行调用的 FFmpeg、FFprobe。以下示例使用 Python 3.12，仓库的 `uv.lock` 为 PyTorch 和 torchaudio 指定了 CUDA 13.0 软件源。Windows 双击入口需要可用的 NVIDIA GPU 和 CUDA 环境。以下安装命令适用于新克隆的项目。

```bash
git clone https://github.com/QIUZHI27/Av-To-Transcript-And-Minutes.git
cd Av-To-Transcript-And-Minutes
ffmpeg -version
ffprobe -version
uv sync --locked --python 3.12
uv run --no-sync python av_to_transcript_and_minutes.py --help
```

已有环境可跳过安装，先运行最后一行检查入口。重新执行 `uv sync` 时要一并指定仍需保留的 `--extra` 选项，避免移除已装的可选依赖。

后文的 `python` 指项目虚拟环境中的解释器。在 PowerShell 中运行 `.\.venv\Scripts\Activate.ps1`，在 Bash 中运行 `source .venv/bin/activate`。也可以不激活环境，直接把命令开头的 `python` 换成 `uv run --no-sync python`。Windows 也可直接使用 `.\.venv\Scripts\python.exe`。

首次使用本地识别会下载所需模型。模型齐备后，本地识别可离线运行，无需 API 密钥。命令行按 `--asr-engine`、环境变量 `ASR_ENGINE`、内置默认值 `qwen` 的顺序选择引擎。下方转写示例显式指定本地 Qwen。只有在材料允许上传时才选择[云端识别](#可选的云端识别)。

### Windows 双击转写

1. 在仓库根目录双击 [会议转写.cmd](会议转写.cmd) 选择文件，也可以把音视频或文件夹拖到脚本上。
2. 程序固定使用本地 Qwen、CUDA 和自动人声分离。多选文件时只处理选中的文件，拖入文件夹时才递归扫描。同一输出目录下的文件复用模型，单个文件失败后继续处理其余文件。
3. 打开素材旁的 `separated_out` 目录查看 Word。此入口只交付会议原文，结束后清理本次临时音轨、识别 JSON 和底稿。再次运行会重新识别。

### 命令行转写

**只要会议原文。** 假设音频为 `20261216.m4a`，主题为「样品试制」。以下命令使用 CUDA 并检查设备，输出 `separated_out/原文-样品试制-20261216.docx`。

```bash
python av_to_transcript_and_minutes.py "20261216.m4a" --meeting --topic "样品试制" --asr-engine qwen --require-gpu --auto-separate --docx-only
```

**批量转写并保留字幕、底稿与缓存。** 以下命令会递归扫描「素材」目录。后续调整姓名或字幕参数时，可以复用匹配的识别结果。

```bash
python av_to_transcript_and_minutes.py "素材" --meeting --asr-engine qwen --require-gpu --srt --vtt --rttm -o "输出"
```

**普通视频转文字。** 省略 `--meeting` 生成普通转写文稿。确定只有一位说话人且不需要区分身份时，可再加 `--no-diarize`。

```bash
python av_to_transcript_and_minutes.py "课程.mp4" --asr-engine qwen --require-gpu
```

`--docx-only` 不保留复用缓存，不能与字幕、RTTM、`--flat`、`--log` 或缓存清理参数合用。需要逐句检查原始识别结果时，使用 `--meeting --raw-transcript`。

## 从原文到纪要

转写管线负责记录谁在何时说了什么。会议纪要由 AI 助手阅读原文后提炼，区分提议、决定和未决事项。`--meeting` 只生成会议原文。已有原文时可以从这一步开始。

### 安装独立纪要技能

基础转写和原文 Word 排版随本仓提供。使用新版纪要版式、结构化导出和原文核对时，另装 [meeting-notes-expert](https://github.com/QIUZHI27/meeting-notes-expert) v1.29.0 或更高版本。以下示例将它装到共享用户技能目录，适用于 PowerShell 和 Bash。已安装时跳过克隆步骤。

```bash
git clone https://github.com/QIUZHI27/meeting-notes-expert.git "$HOME/.agents/skills/meeting-notes-expert"
python "$HOME/.agents/skills/meeting-notes-expert/scripts/validate_minutes.py" --selftest
```

工具依次检查 `MEETING_SKILL_DIR` 指向的技能目录、`~/.agents/skills/meeting-notes-expert` 和 `~/.claude/skills/meeting-notes-expert`。自定义目录应包含 `scripts/validate_minutes.py`。未找到技能时仍可转写和使用基础排版，完整纪要校验与导出需要安装该技能。

### 用示例验证 Word 和 JSON

无需录音或识别模型。安装好项目依赖和纪要技能后，在转写项目根目录执行以下两条命令。示例取自虚构会议[样品试制与交付安排](https://github.com/QIUZHI27/meeting-notes-expert/blob/main/references/agenda-example.md)。

```bash
python tools/word_layout.py "$HOME/.agents/skills/meeting-notes-expert/references/agenda-example.md" -o demo
python tools/minutes_quality.py demo/agenda-example.docx --check --export --out demo/agenda-example.json
```

| 首次运行的文件 | 可核对的结果 |
| --- | --- |
| `demo/agenda-example.docx` | 七项基本信息、六节正文、一张六列待办表。3 行任务，表头另计。 |
| `demo/agenda-example.json` | `document_kind` 为 `agenda`，`document_status` 为 `complete`，含 3 条决议、3 项待办。 |

重复运行时 Word 会另存为带序号的新文件。请把第二条命令中的输入路径改成第一条命令实际打印的路径，`--out` 指定的同名 JSON 会被覆盖。

### 撰写和交付自己的纪要

将会议原文交给已加载纪要技能的 AI 助手，例如这样说明需求。

> 请根据原文整理一份 Word 会议纪要。每个议题先写决定所依据的讨论，再写决议。没定下来的事项注明原因。把会上明确安排的工作放进待办表，交付前对照原文核对数字、负责人和时限。

使用 UTF-8 Markdown 底稿时，先核对内容，再输出 Word。以下命令假设底稿在项目根目录，原文沿用上方单文件示例的输出路径。

```bash
python tools/minutes_quality.py "纪要-样品试制-20261216.md" --check --source "separated_out/原文-样品试制-20261216.docx"
python tools/minutes_eval.py "纪要-样品试制-20261216.md" --source "separated_out/原文-样品试制-20261216.docx" --gate
python tools/word_layout.py "纪要-样品试制-20261216.md" -o "交付"
```

- **从已有底稿单独出稿**　`tools/word_layout.py` 只处理指定的 Markdown 文件。用 `纪要-` 或 `总结-` 作为文件名前缀，便于识别文种。
- **随原文一起交付**　单个素材用 `--docx-only` 时，可加 `--companion-docx "定稿.docx"` 原样附上已审定的 Word，或加 `--companion-md "纪要-样品试制-20261216.md"` 转换指定底稿。两项互斥。
- **总结稿**　沿用听脑风格。用 `>` 加空格写开篇概要，有可靠时间戳时用 `## [03:20] 议题` 生成可点击的章节速览。原文和总结的页码居中显示为 `-n-`。

### 常规纪要版式

标题与主题居中。底稿按顺序列出会议主题、会议时间、会议地点、主持人、记录人、参会人员、缺席人员，缺失项填「—」。Word 自动将时间、地点与主持人、记录人分栏，长字段改用通栏。参会和缺席名单各占一行或多行。

| 章节 | 内容 |
| --- | --- |
| 一、会议目的 | 交代背景和需要解决的问题。 |
| 二、会议议程 | 按顺序列出议题。 |
| 三、会议内容摘要 | 每个议题分别写核心讨论和结论或决议。未决时写明「未形成决议」及原因。 |
| 四、待办事项 | 按序号、待办任务内容、责任人、协办人、完成时限、备注列出任务，一行一事。 |
| 五、下次会议计划 | 列出预计时间、预计议题，未确定的项目写「待定」。 |
| 六、其他需要说明的事项 | 写清待协调、上报或延期的事项，确无补充写「无」。 |

待办表无底色，表头与责任人加粗，跨页重复表头。责任人或截止时间未确定时填「待定」，未提及协办人时填「—」。没有任务时保留表头，写明「本次会议未形成待办任务。」

采用 A4 纵向，四边留 25 毫米。章标题和议题标题分别用 16、14 磅黑体，正文用 12 磅宋体。页脚左侧显示主题，右侧显示动态页码与总页数。详见[完整排版规范](https://github.com/QIUZHI27/meeting-notes-expert/blob/main/references/reading-layout.md)。

## 识别与字幕

### 本地模型和可选依赖

| 用途 | 本地模型或组件 |
| --- | --- |
| 语音识别 | Qwen3-ASR-1.7B，ModelScope 标识为 `Qwen/Qwen3-ASR-1.7B-hf` |
| 会议说话人分离 | pyannote community-1，模型标识为 `pyannote/speaker-diarization-community-1` |
| 轻量说话人分离 | FunASR 的 FSMN-VAD 与 CAM++ |
| 人声和背景音分离 | Demucs 的 `htdemucs` |
| 字幕对齐 | `fa-zh`，或可选的 Qwen3-ForcedAligner-0.6B |

`uv sync --locked --python 3.12 --extra mcp --extra aed --extra fuzzy` 可同时安装 MCP、AED 和拼音模糊匹配依赖。AED 还需要 FireRedASR2S 源码和权重。按需追加 `--extra cloud`。使用 pip 的环境可参考 [requirements.txt](requirements.txt)，请核对 PyTorch、torchaudio 与 CUDA 的兼容性。

### 选择识别引擎

| `--asr-engine` | 适用场景 |
| --- | --- |
| `qwen` | 默认的本地多语言识别。 |
| `aed` | 使用 FireRedASR2-AED 识别中文、英语和粤语，需单独配置。 |
| `auto` | 按 `--language` 路由，中英粤选择 AED，其他语言或指定 `--dialect` 时选择 Qwen。 |
| `cloud` | 用阿里云百炼识别，适用于允许上传的材料，可能产生费用。 |

更换识别引擎会重新识别。普通替换词和说话人显示名可在缓存命中时重新出稿。用 `--asr-extra=--no-resume` 可关闭引擎的分批续跑。

### 可选的云端识别

云端模式会把音频和热词发送给阿里云百炼。仅处理允许上传的材料。安装 `cloud` 可选依赖，配置环境变量 `DASHSCOPE_API_KEY`。默认使用 [Filetrans](https://help.aliyun.com/zh/model-studio/qwen-audio-asr-filetrans-http-api)（`qwen-audio-3.1-asr-flash-filetrans`），异步转写整份录音，返回句级时间戳，会议模式下由云端区分说话人。

**转写本地录音**　另需配置以下四个 OSS 环境变量。请使用私有存储桶，避免把密钥或签名链接写进脚本、日志或版本库。

| 环境变量 | 用途 |
| --- | --- |
| `OSS_ACCESS_KEY_ID`、`OSS_ACCESS_KEY_SECRET` | 对临时对象有上传、读取和删除权限的访问凭据 |
| `OSS_ENDPOINT` | 存储桶所在地域的公网服务地址 |
| `OSS_BUCKET` | 存储桶名称 |

```bash
python av_to_transcript_and_minutes.py "会议录音.m4a" --meeting --asr-engine cloud
```

程序将音频上传到存储桶的 `av-transcribe/` 前缀，生成仅供临时读取的签名链接，提交任务并轮询结果。任务结束后自动删除本次上传的私有临时对象，并核实删除结果。若进程被强制终止或清理失败，请核对存储桶中的残留对象。

**使用已有链接或切换模型**　在上面的命令后追加以下参数。`--cloud-model auto` 与 `--cloud-model filetrans` 都使用 Filetrans。原有的 `--asr-extra "--cloud-model understanding"` 写法仍可用。

| 追加参数 | 用途 |
| --- | --- |
| `--cloud-url "<音频链接>"` | 由 Filetrans 读取已有 HTTP(S) 链接，跳过上传和 OSS 配置。请保留与链接对应的本地输入文件，确保链接在任务期间可访问。分人时链接须指向单声道音频。 |
| `--cloud-model understanding` | 手动选择 [Qwen Audio 3.1 Understanding](https://help.aliyun.com/zh/model-studio/audio-understanding)，直接发送本地音频，无需 OSS。 |
| `--cloud-model omni` | 使用 Omni 逐段转写，模型本身只返回文字。 |

**Understanding 的长录音处理**　程序通过原生 HTTP 接口发送 Base64 编码的 16 kHz 单声道 WAV。单次请求最多 10 分钟，程序以每段 340 秒为目标，在附近低能量处连续分段。模型返回逐句的说话人和时间。本地 CAM++ 跨段匹配声纹，无法可靠匹配时保留独立编号，不能用编号总数推算参会人数。长句拆分后的字幕切点按比例估算。遇到特定 HTTP 400 输出错误、格式不完整或疑似截断时，只拆分出错的片段重试，每个初始片段最多二分 8 次。若仍未完成全部片段，整份录音记为失败。

**费用和缓存**　Filetrans 失败后不会自动切换模型。手动重提或改用其他模型可能再次计费，先核对任务状态。实际价格与可用额度请查[百炼计费表](https://help.aliyun.com/zh/model-studio/model-pricing)及账户控制台。不同子模型的结果分别缓存，可在 `manifest.json` 或 `--json` 响应中查看 `options.cloud_model`。

### 说话人、人声与字幕

- **本地说话人分离**　需要本地分人时，会议模式的 `--diarize-engine auto` 优先探测 pyannote，未安装时回退到 CAM++。使用 pyannote 时，已知人数可用 `--num-speakers`，只知道范围时用 `--min-speakers` 和 `--max-speakers`。pyannote 默认每 900 秒分块，相邻块重叠 30 秒，通过声纹合并标签。
- **身份与声道**　`--names "0=张三,1=李四"` 修改显示名。`--speaker-db` 可跨文件复用声纹。双人分声道录音可用 `--split-channels` 按声道分轨。编号可能随识别变化，改名之前先抽听确认。
- **人声分离**　纯人声可以用 `--no-separate`。`--auto-separate` 对音频按电平差估算，达到 35 dB 时跳过 Demucs，视频仍做分离。该方法无法可靠区分音乐和人声，含背景音乐时可保留默认分离。
- **字幕**　SRT 和 WebVTT 共用时间轴，RTTM 单独记录说话人时间区间。Understanding 和 Filetrans 直接使用云端句级时间。需要本地对齐时，`--align-engine` 可以选择 `auto`、`fa-zh` 或 `native`。多语言对齐依赖模型和运行库，回退到中文对齐器时需抽查外语时间戳。`--min-dur` 默认 700 毫秒，`--max-cps` 默认每秒 12 字，`--max-line` 最小为 8。
- **转写细节**　`--raw-transcript` 保留逐句粒度。`--low-conf-mark` 默认阈值为 0.6，低置信度段落标注「待校对」。`--itn` 支持中文数字规范化，`--denoise` 用于强噪声录音，`--emotion` 可选输出情绪打分。

### 热词和纠错

参考 [hotwords.example.txt](hotwords.example.txt) 和 [replace_dict.example.txt](replace_dict.example.txt)。根目录的 `hotwords.txt` 每行一个热词，影响识别。`replace_dict.txt` 每行一条 `错词=>正确词`，用于识别后替换。实际词表文件只保存在本地，云端识别会随请求发送热词内容。

临时使用 `--replace "色差单=>色卡单"`，需要写回词典时再加 `--replace-save`。安装 `fuzzy` 可选依赖后，可通过 `--asr-extra=--fuzzy` 启用拼音模糊匹配。长词跨越字幕边界时应复核。

## 常用参数

| 参数 | 说明 |
| --- | --- |
| `--meeting` | 生成带时间戳和说话人标签的会议原文 |
| `--topic "主题"` | 按主题和日期命名原文，方便与同名纪要匹配。 |
| `--require-gpu` | CUDA 实测失败时停止，避免静默切换设备。 |
| `--auto-separate` | 按录音条件选择是否做人声分离，不能与 `--no-separate` 同用。 |
| `--raw-transcript` | 保留逐句粒度、语气词和独立应答，跳过抢话校对。旧缓存没有保留清洗前的文字时，需要加 `--force` 重新识别才能回查 |
| `--also-file 文件` | 与 `--docx-only` 同用，可重复传入选中的文件。多文件模式不接收单份附稿或 `--include-transcript` |
| `--reconcile-overlap` | 实验性中文会议抢话校对，默认关闭。需 CUDA、本地识别、`--meeting` 和 pyannote，不支持分声道 |
| `--no-diarize` | 单人素材跳过说话人分离，与 `--meeting` 互斥 |
| `-o` / `--output` | 输出目录，默认输入旁 `separated_out/` |
| `--asr-engine qwen\|aed\|auto\|cloud` | 识别引擎 |
| `--cloud-model auto\|filetrans\|understanding\|omni` | 选择云端子模型，默认 `auto` 使用 Filetrans |
| `--cloud-url` | Filetrans 已有音频链接，仅限单文件，不能与目录、监视或分声道模式同用 |
| `--asr-extra "--batch-size 8 --no-shared-frames"` | Qwen 以原顺序固定每批 8 段，同时关闭 pyannote 声纹帧共享，供复核 |
| `--asr-extra=--no-pyannote-batch` | 仅关闭 v2.12 的 pyannote GPU 批处理，保留 v2.11 的声纹帧共享与 Qwen 自动批量 |
| `--diarize-engine auto\|pyannote\|campp` | 本地说话人分离引擎 |
| `--num-speakers` / `--min-speakers` / `--max-speakers` | 人数约束（pyannote） |
| `--pyannote-chunk-s` / `--pyannote-overlap-s` | 分块时长与块间重叠，默认 900 / 30 秒 |
| `--srt` / `--vtt` / `--rttm` | 字幕与说话人日志（SRT 和 VTT 共用一次对齐） |
| `--align-engine auto\|fa-zh\|native` | 本地字幕对齐后端 |
| `--min-dur` / `--max-cps` / `--max-line` / `--merge-gap` | 字幕最短时长、阅读速度、单条字数、合并间隔 |
| `--names "0=张三,1=李四"` | 说话人真名映射，不触发重转 |
| `--hotwords` | 热词偏置，未指定时自动加载根目录 `hotwords.txt` |
| `--replace "错=>对"` | 确定性专名纠错 |
| `--replace-file` / `--replace-save` | 纠错词典读取与回写，裸写走根目录 `replace_dict.txt` |
| `--itn` / `--itn-backend` | 中文逆文本正则化与后端选择 |
| `--speaker-db` | 声纹库，裸写或 `auto` 用输出目录 `speaker_db.json` |
| `--split-channels` | 双人分声道素材按声道分轨 |
| `--threshold` | campp 声纹聚类阈值，默认 0.75 |
| `--low-conf-mark` / `--no-conf-mark` | 低置信度段落标记阈值（默认 0.6）与关闭 |
| `--asr-extra=--no-resume` | 关闭引擎层分批转写的断点续跑 |
| `--emotion` | 8 类情绪打分 |
| `--denoise` | ZipEnhancer 降噪 |
| `--vad auto\|fsmn\|firered` | VAD 后端，`auto` 按用途选 |
| `--language` / `--dialect` | 强制语言 / 声明方言 |
| `--asr-extra "--fuzzy --min-seg 300"` | 其余引擎参数原样透传，变更后自动重转 |
| `--asr-extra=--rescue-short` | 碎段扩边确认，默认关闭，用于区分静音与人声 |
| `--demucs-model` | 分离模型，换模型自动重跑 |
| `--no-separate` / `--no-asr` | 跳过人声分离 / 只拆轨与分离 |
| `--watch DIR` | 目录监视 |
| `--clean` / `--flat` | 清中间件 / 平铺成稿 |
| `--docx-only` / `--companion-docx` / `--companion-md` | 仅交付原文 Word，可从 Word 定稿或 Markdown 底稿附带一份指定的总结稿或纪要 Word |
| `--log` / `--verbose` | 落运行日志 / 实时透传子进程输出 |
| `--json` | 结果打成单个 JSON 到 stdout（进度走 stderr），退出码见下文 |
| `--force` | 强制重新处理，工作目录中的成稿可能被覆盖。已手工改稿时先换输出目录。 |

完整参数见 `python av_to_transcript_and_minutes.py --help`。工作模式可使用 `--watch DIR` 监视目录，程序在素材大小稳定后开始处理。多份文件中有失败时会继续处理其余文件，最终返回非零退出码。

## 输出文件

默认输出在 `separated_out/`，也可用 `-o` 指定。`--docx-only` 将 DOCX 直接交付到输出目录。工作模式会在输出目录中按来源和素材组织文件，实际位置以 `manifest.json` 中各项的 `work_dir` 和 `artifacts` 为准。

| 文件 | 说明 |
| --- | --- |
| `无声视频.mp4` / `完整音轨.m4a` | 拆轨产物（仅视频输入） |
| `人声.wav` / `背景音.wav` | Demucs 分离结果 |
| `人声_转写用.wav` | 噪声门清理后供转写的版本 |
| `转写结果*.json` | 结构化结果（分段、文本、时间戳、置信度、情绪），按参数指纹缓存 |
| `转写文稿-<名>.md/.docx` | 普通模式成稿 |
| `会议原文-<名>.md/.docx` | 会议模式成稿，按发言块整理，保留时间戳和说话人 |
| `会议原文-<名>.srt/.vtt/.rttm` | 字幕与说话人日志 |
| `manifest.json` | 整次运行的参数、耗时、状态、工作目录和文件清单。 |

不指定主题时沿用素材名。加 `--topic "样品试制"` 后，会议原文按 `原文-样品试制-20261216` 命名，普通转写按 `转写-样品试制-20261216` 命名。日期先取素材名中的八位日期，找不到时取文件修改日期。文件名中的路径分隔符会替换为下划线。

### 阅读与复核原文

原文首行保留 `[分:秒] 说话人：发言内容` 的形式，超过一小时显示为 `[时:分:秒]`。发言占比和重叠时长可单独统计。默认的可读稿会进行以下处理。

- 同一发言人、间隔 2.5 秒内的连续语句合并成一块，只有说话人真正换人才起新行
- 极短应答（≤8 字、≤2.5 秒、说完且无内部停顿）内联进前一段，形如 `〔小林：嗯。〕`，保留归属，不打断主线
- 过滤纯语气块和已知的外语应答音。保留 `ERP`、`OK`、好、对及含外语专名的长句。校对标记跟随原始段号，同文异人不会相互影响
- 时间戳超过 1 小时自动带小时位（`1:52:09`），1 小时内保持 `52:09`
- 单个发言块超过 200 字按句切段，续段不带时间戳前缀

**抢话校对**是实验功能，默认关闭。下列命令需要本地 Qwen、CUDA 和 pyannote，适用于中文会议。

```bash
python av_to_transcript_and_minutes.py "录音.wav" --meeting --asr-engine qwen --require-gpu --diarize-engine pyannote --reconcile-overlap
```

程序只给重叠发言做 fa-zh 逐字对齐。两路连续相同的中文超过 8 字、字时段重合、独占时间轴在两路上均有至少 80% 的有效发音时长指向同一人时，才考虑删去另一人的完整重复分句。短应答、检测到的反对意见、某人仅有的发言及证据不足的片段均保留。仅开启去重无法补回识别遗漏的声音。实际会议请抽听复核。

短插话复听另加 `--asr-extra`，默认关闭。该选项需要普通话、本地 Qwen、`pypinyin`（已有的 `fuzzy` 可选依赖包含它）和 [TorchAudio Conv-TasNet](https://github.com/pytorch/audio/blob/main/src/torchaudio/pipelines/_source_separation_pipeline.py) 的[双人分离权重](https://download.pytorch.org/torchaudio/models/conv_tasnet_base_libri2mix.pt)。示例假设文件已放在当前目录，程序会校验 SHA-256，不自动下载。

```bash
python av_to_transcript_and_minutes.py "录音.wav" --meeting --asr-engine qwen --require-gpu --diarize-engine pyannote --reconcile-overlap --asr-extra="--short-separator conv_tasnet_base_libri2mix.pt"
```

程序只复听已经分出第二人时间段的短句。它在 GPU 上分离两路声音，按插话前后的能量变化选取短句音轨，再对照无上文和有上文的两次识别。音轨不清晰、多人同时插话或证据不足时保留原文。复听不改变默认参数、时间轴、字幕和 RTTM，也不能恢复完全漏掉的说话人分段。

如果本机已装 FireRedASR2-AED，可在上述 `--asr-extra` 的引号内追加 `--short-confirm-aed`。两次复听都提示漏掉否定时，FireRed 核对原声，独立结果一致且置信度足够高才补回否定。已有反对意见不会被反向覆盖。

当插话疑似被记到主讲人名下时，程序先检查短句串音及主讲段内唯一的完整分句，再按整段重新分离。只有 Qwen 和 FireRed 各自核对短句与主讲人其余全文都相符时，才能同时修正两人的文字。未解决的冲突保留原话，逐段响应的 `review_conflict` 给出另一种读法，运行统计的 `overlap_review.short_recovery.unresolved_ms` 列出复核位置。

需要额外复核时，在 `--asr-extra` 中同时启用 `--short-confirm-aed --review-short-turns`。此选项默认关闭。

- 两人交接后，短答末尾须至少有 400 毫秒独讲，才核对尾音。对疑似误识为“了”的轻声助词，先核对原音的声母和韵腹，再用两个切点复听末音，并由两个引擎核对元音。对可能多识的尾字，要求完整解码存在分歧、尾音能量衰减且集中在低频、两个切点都由 Qwen 和 FireRed 确认相同的短句。遇到数字争议时，只有表示等候的短语末尾孤立的“一”与语气词混淆才继续核对。原音频、原始稿、字幕和时间轴均保留。
- 两人会话中，如果长句内的另一人只留下极短空段、低置信外语碎片或没有分段，程序会在两个时间窗口内检查双声活动。复听从原始 16 kHz 音频中减去分离出的主讲声，保留短答的高频辅音。仅当两次分离的位置和文字一致，且 FireRed 支持该字时，才在可读稿里补入短答。新补的发言行带 `review_added=true`，`unreviewed_text` 为空。原始稿、字幕和 RTTM 沿用原轨。
- 长句后单独出现的低置信外语单音或切碎的近音字，会连同上文一起核对。完整短答可能沿用了前一长句的说话人标签，此时需 Qwen 和 FireRed 都确认全文，且 CAM++ 和 WeSpeaker 在原段与去掉两端的核心段上都支持另一人，才更正归属。
- 首音被盖住时，复听结果须得到另一引擎的支持。对于转写为空的极短片段，还要扩大分离范围，在两种无提示窗口中确认同一单字。
- 同一句话出现在两人名下时，短句保留。只有两路分离后的全文都经 Qwen 和 FireRed 核对，且在插话时段能定位主讲人的其他发音，才去掉长句中重复的完整分句。两人确实说了同一句时保留两份。
- 对与相邻发言隔开的短句，检查是否有单个音节被误拆成两个字。程序会核对能量峰、读音和两种裁剪边界下的双引擎结果。两人会议中，只有一人有文字、另一人仅有空碎片时，整句复听须吻合，且每人至少有三段独立长句。CAM++ 与 WeSpeaker 对整句和有字区间都支持换人，才修正归属。声纹复核需要本地 ModelScope 缓存中的 CAM++ 和 pyannote community-1 的 embedding，缺失时保留原归属并记录降级。

- 两人先后发言时，如果前句中有唯一一个字与短答末字声韵相同、声调不同，程序保留原停顿联听两句。只有 Qwen 联听、带上文的短答复听和 FireRed 独立联听相符，前句和短答其余文字不变，末字时间戳落在短答内，才采纳新读法。只有上下文提示或两种读法都出现在前句时保留原文。
- 长句与另一人的短答紧接或轻微交叠时，用两种窗口分离人声。交接前后占主导的声轨须互换，各自至少强 20 分贝。程序核对连续的双人发声，并用 10 毫秒与 40 毫秒两种帧长交叉检查音节边缘。只补入有两次分离证据的区间。交接点附近只有两位说话人的极短空碎片时，也能复核。单凭缺少分离证据不会删去原始检测。

升级后首次启用 `--review-short-turns` 会重新识别，其他模式沿用原缓存。原始分段、字幕和 RTTM 保持不变。`--json --include-transcript` 中的 `unreviewed_text` 和 `unreviewed_spk` 分别保留修改前的文字与说话人编号。复核了重叠位置时，`overlaps` 给出合并后的区间，`unreviewed_overlaps` 保留原始检测。使用 `--raw-transcript` 可查看原始版本。上下文不足、语气词弱读、极短发言和声线相近时仍可能误识别，关键意见请回听。

### 纪要核对与交付

工作模式收尾时，管线在素材工作目录和录音所在目录依次查找配套纪要，优先匹配 Markdown，再匹配 Word。使用 `--topic` 时匹配同主题、同日期的 `纪要-主题-日期`，否则匹配 `会议纪要-素材名`。找到后依次调用校验与导出、跨节重复检测和交付稿清洗。`--docx-only` 只接收明确指定的附稿。

- **核对原文**　`--source` 可指定原文 Word 或 Markdown。`tools/minutes_quality.py` 检查结构和数字、责任人等信息，`tools/minutes_eval.py --gate` 可将未达标的结果转换成非零退出码。模糊指代、观点归属和会议是否达成共识仍需复核。
- **导出 JSON**　[Schema v4](https://github.com/QIUZHI27/meeting-notes-expert/blob/main/references/minutes-schema.json) 中，常规纪要的 `document_kind` 为 `agenda`。`action_items` 包含 `id`、`task`、`owner`、`collaborator`、`due`、`note`，无任务时返回空数组。`decisions` 保存决议，`decision_texts` 保留纯文本。`document_status` 取值为 `complete`、`degraded` 或 `failed`。
- **查重**　`tools/check_minutes_dup.py` 比对不同章节中的相似句子，标记疑似重复处。正文以约 2,000 字、4 页内为参考。篇幅较长时先检查重复，保留必要事实和限制条件。
- **交付前清洗**　原文核对需要的出处留在工作底稿。匹配到 Word 交付稿时，清洗工具会移除特定格式的内部出处标注。20 字以上的逐字引文只提示，由撰稿人对照原文处理。Markdown 底稿不参与清洗。

单独检查时，使用 `--check` 可避免改写原件。需要清洗时，为 `strip_minutes_sources.py` 指定第二个文件名可另存副本。

```bash
python tools/check_minutes_dup.py "纪要.docx" --strict
python tools/strip_minutes_sources.py "纪要.docx" --check
python tools/strip_minutes_sources.py "纪要.docx" "交付.docx"
```

### 缓存与清理

工作模式保留中间音频和识别缓存。`--flat` 将成稿另存到素材目录，`--clean` 删除可重建的中间件。清理后再次识别需重新计算。需要批量释放磁盘空间时，先用 `--dry-run` 查看候选文件。

```bash
python tools/prune_cache.py out/ --max-age 7 --dry-run
python av_to_transcript_and_minutes.py -o out/ --prune-cache --cache-max-size 20G
```

`--cache-max-age 30` 和 `--cache-max-size 20G` 也可与转写任务合用，启动时先清理。年龄按目录中最新文件计算，容量按最旧目录优先处理。两项同时指定时按并集筛选。清理仅针对可重建的中间文件，保留成稿。

MCP 每次新投递时保留最近 50 个已结束任务（`AV2M_JOBS_KEEP` 可调）。排队中、运行中、归属不明和含额外文件的目录不会被删除。已结束任务的 `run.log` 超过 2 MiB 时只留尾部（`AV2M_LOG_MAX_BYTES` 可调）。任务快照含全文，会随任务清理，输出目录里的成稿保留。

视频拆轨需要两个输出时，FFmpeg 只打开一次源文件。拆轨、转码、分声道和噪声门先写临时文件，命令成功且各输出非空后再逐个替换正式文件。缓存清理同时识别带来源标记的 `source-*/<素材名>/` 隔离目录。在有来源标记的目录内，超过 24 小时的 `.av-media-*` 暂存文件才参与原有年龄和容量判定。

## 工具与检索

| 工具 | 用途 |
| --- | --- |
| [word_layout.py](tools/word_layout.py) | 从已整理的 Markdown 底稿生成 Word。 |
| [minutes_quality.py](tools/minutes_quality.py) | 调用独立纪要技能，校验内容并导出 JSON。 |
| [minutes_eval.py](tools/minutes_eval.py) | 检查数字、责任人和必填章节，支持自动化验收。 |
| [strip_minutes_sources.py](tools/strip_minutes_sources.py) | 清理内部出处并提示需要改写的长引文。 |
| [check_minutes_dup.py](tools/check_minutes_dup.py) | 查找跨节重复表述。 |
| [speaker_timeline.py](tools/speaker_timeline.py) | 从识别 JSON、会议原文 Word 或 RTTM 绘制说话人时间轴。 |
| [meeting_index.py](tools/meeting_index.py) | 用 SQLite FTS5 建立全文索引，按关键词、说话人或待办检索。 |
| [prune_cache.py](tools/prune_cache.py) | 预览或清理可重建的转写缓存。 |
| [mcp_server.py](tools/mcp_server.py) | 通过标准输入输出提供 MCP 服务。 |

**从 Word 原文生成说话人时间轴**　下方命令读取单文件转写示例中的发言时间和姓名。Word 原文只有发言起点，工具会用下一段的起点估算结束时间。需要精确区间时可使用转写结果 JSON 或 RTTM。

```bash
python tools/speaker_timeline.py "separated_out/原文-样品试制-20261216.docx" -o 时间轴.html
```

**检索原文**　`meeting_index.py add` 扫描目录中的 Markdown 和转写 JSON。只有 Word 的交付目录不会产生索引记录。以下命令使用上方批量转写示例保留的「输出」目录。把关键词和说话人换成素材中的实际内容。

```bash
python tools/meeting_index.py add "输出" --db demo/meetings.db
python tools/meeting_index.py search "标准光源" --speaker 陈雨 --db demo/meetings.db
```

**查询待办**　用纪要技能附带的 Markdown 示例即可验证。两条查询都能在示例中找到陈雨负责的「核对色差」，完成时限为 12 月 21 日。

```bash
python tools/meeting_index.py add "$HOME/.agents/skills/meeting-notes-expert/references/agenda-example.md" --db demo/meetings.db
python tools/meeting_index.py open --owner 陈雨 --db demo/meetings.db
python tools/meeting_index.py open --topic 核对色差 --since 2026-12-01 --db demo/meetings.db
```

示例用 `--db` 指定独立数据库，建议为真实会议另选数据库。省略该参数时，工具读取 `AV2M_INDEX`，默认路径为 `~/.av2m/meetings.db`。索引和 MCP 任务快照可能包含会议全文与文件路径，请妥善保管。

跨会议检索按三字滑窗建索引，三字及以上的词走 FTS5，一到两个字走 LIKE 字面匹配。索引识别 `[mm:ss]` 和 `[h:mm:ss]`，无时间戳的续段归入上一位发言人。每份文件在独立事务中更新。旧索引中未改动的长会议原文需执行一次 `python tools/meeting_index.py add <原目录> --force` 才能补齐之前漏掉的段落。

## 接入 MCP 客户端

安装 `mcp` 可选依赖后，在支持 stdio 的客户端注册本地服务。下方为配置示意。按客户端要求填写项目虚拟环境中 Python 解释器和服务脚本的绝对路径。

```json
{
  "av2m": {
    "type": "stdio",
    "command": "<Python 解释器绝对路径>",
    "args": ["<仓库路径>/tools/mcp_server.py"],
    "enabled": true
  }
}
```

服务支持 MCP Python SDK 1.x 的 `FastMCP` 和 2.x 的 `MCPServer`。以下 10 个工具覆盖任务提交、结果读取、检索和纪要核对。

| 工具 | 用途 |
|---|---|
| `transcribe_start` | 提交后返回 `job_id`，同路径、指纹和配置复用任务 |
| `transcribe_status` | 查状态，`wait_seconds` 可做有界长轮询（上限 25 秒） |
| `transcribe_result` | 分页取逐段结果，返回 `has_more`，读取全部分页后再总结 |
| `transcribe_cancel` / `transcribe_list` | 取消任务、列出最近任务 |
| `search_meetings` / `index_meetings` | 跨会议 FTS5 检索与建索引 |
| `render_timeline` | 说话人泳道图 HTML |
| `export_minutes` | 纪要结构化导出成 JSON（待办、决策、各节） |
| `eval_minutes` | 纪要质量门禁（编造数字、溯源率、必填节、出处覆盖） |

提交后保存 `job_id`，用 `transcribe_status` 查看状态。`wait_seconds` 单次最多等待 25 秒，长任务可再次查询。状态为 `completed` 时，调用 `transcribe_result` 读取每一页，直至 `has_more` 为 `false`。取消运行中的任务后，继续查询直至确认结束。

<details>
<summary>任务复用、超时、资源地址和分页</summary>

- `transcribe_start` 的 `options` 使用类型和枚举校验，未知字段会被拒绝。工具提供结构化结果和读写属性声明。
- 云端转写用 `{"asr_engine":"cloud"}`，默认使用 Filetrans。手动选择 Understanding 时传入 `{"asr_engine":"cloud","cloud_model":"understanding"}`。请在 MCP 服务进程的环境中配置[相应凭据](#可选的云端识别)。
- 可按需读取 `meeting://{stem}/transcript`、`meeting://{stem}/minutes` 和 `meeting://{stem}/timeline`。同名资源可用 `meeting://{job_id}/transcript` 精确定位。
- 仅有全文的单人转写返回一段，起止时间为 0 表示没有时间戳。旧任务存在多个候选缓存时请重新提交。

`transcribe_start` 把状态写入 `~/.av2m/jobs/`（`AV2M_JOBS` 可覆盖）。多个本机 MCP 服务共用该目录时，`filelock` 保证一次只执行一条管线，每个服务最多排队 100 个任务。单任务默认最多运行 24 小时，可通过 `AV2M_JOB_TIMEOUT` 设置秒数。独立 CLI 不参与这条队列。

提交时结合源绝对路径、文件元数据、首尾各 1 MiB、参数、默认词表和引擎配置判断复用。主管线仍按完整源文件哈希隔离工作目录。已完成任务复用前还检查结果快照和成稿哈希。排队期间更换素材会使任务失败，请重新提交。

独立监控进程接手后，即使提交进程退出，只要监控进程仍在运行，新会话就能按原编号查询或取消。部分宿主（如 Windows 上的 MCP SDK 2.3）关闭会话时会结束整个进程树。此时或任务还在内存队列中就断开时，状态查询会返回 `failed` 和 `interrupted=true`。确认原管线已停止后，用相同路径和配置再次提交。身份未变时沿用原编号，并复用仍有效的缓存。不会自动重新执行磁盘中的历史命令。

新快照超过 128 段时会生成 `pages.json`，记录每块的字节位置、校验值和说话人等元数据。分页只解析涉及的块。旧快照或分页索引损坏时回退到整份快照，所读正文校验失败时拒绝提供该页。SQLite 同步记录每份文件的全文索引行号范围，更新时用会议编号和区间双重校验，旧库会在下一次更新相关文件时补齐。

</details>

### 命令行 JSON 接口

单文件转写时，`--json --include-transcript` 把逐段原文写入标准输出的 `transcript` 字段。运行清单不包含该字段。`--json` 模式的进度与日志走标准错误流，标准输出保留给单个 JSON 对象。

| 退出码 | 含义 |
| --- | --- |
| `0` | 运行成功 |
| `1` | 至少一份素材处理失败 |
| `2` | 参数错误 |
| `20` | 输入不存在 |
| `30` | 参数冲突 |

## 项目结构

| 入口 | 用途 |
| --- | --- |
| [av_to_transcript_and_minutes.py](av_to_transcript_and_minutes.py) | 组织拆轨、人声分离、说话人分离、转写和出稿。 |
| [scripts/meeting_launcher.py](scripts/meeting_launcher.py) | Windows 文件选择、按输出目录分组和批量启动。 |
| [skills/funasr-transcribe](skills/funasr-transcribe) | 识别技能、引擎脚本及[进阶配置](skills/funasr-transcribe/references/advanced.md)。 |
| [tools](tools) | Word、纪要核对、检索和 MCP 服务。 |
| [pyproject.toml](pyproject.toml) 和 [uv.lock](uv.lock) | 项目版本、可选依赖和锁定版本。 |
| [docs/project-info.md](docs/project-info.md) | 模块分工、运行环境和历史显存测量。 |
| [tests](tests) 和 [GitHub Actions](.github/workflows/tests.yml) | 回归测试与持续集成。 |

## 验证与质量基线

### 离线检查

以下命令使用合成数据、测试样例或临时目录，无需真实会议录音。要覆盖新版纪要排版和导出，请同时安装独立纪要技能。

```bash
python tests/test_tools_units.py
python tests/test_meeting_regressions.py -v
python tests/test_word_layout.py
python tests/test_workflow.py
python tests/test_backend.py
python tools/minutes_quality.py --selftest
python tools/minutes_eval.py --selftest
python scripts/check_skill_sync.py --selftest
python scripts/check_shared_rules.py --selftest
```

开发者可把 `meeting-notes-expert` 仓库与本仓放在同一父目录下，使用以下命令核对用户级安装和两仓共享规则。

```bash
python scripts/check_skill_sync.py
python scripts/check_shared_rules.py
```

`--user-root` 可以指定技能安装根目录。`scripts/check_skill_sync.py --fix` 会把独立仓库的文件复制到用户级安装，使用前先核对并保留本机修改。只有当前仓库时，跨仓检查可能跳过，请留意输出。

CI 的 `offline` 组在 Python 3.10 和 3.12 上安装 NumPy、SciPy，检查语法并用合成文本验证评分、抢话校对与生成逻辑。`skill-minutes` 组验证 Word 交付与纪要工具，`engine-units` 组验证识别引擎的纯函数，`mcp-e2e` 组通过 stdio 验证 MCP 1.x 和 2.x。`quality-baseline` 组只验证入口与环境自检。需要模型和显卡的质量门槛在本机执行。

<details>
<summary>引擎单测、MCP 握手与完整管线测试</summary>

```bash
python skills/funasr-transcribe/scripts/test_qwen_asr_units.py
python skills/funasr-transcribe/scripts/test_cuda_batching.py
python skills/funasr-transcribe/scripts/test_pyannote_cuda.py
python skills/funasr-transcribe/scripts/test_split_and_cluster.py
python skills/funasr-transcribe/scripts/test_v25_upgrade_units.py
python skills/funasr-transcribe/scripts/test_pyannote_chunking.py
python skills/funasr-transcribe/scripts/test_itn_zh.py
python skills/funasr-transcribe/scripts/test_cloud_units.py
python skills/funasr-transcribe/scripts/test_cache_fingerprint.py
python skills/funasr-transcribe/scripts/test_firered_mem_patch.py
python tests/test_mcp_e2e.py
python benchmark_quality.py --selftest
python tools/check_minutes_dup.py --selftest
python tools/strip_minutes_sources.py --selftest
```

MCP 握手测试需要安装 `mcp` 可选依赖。完整的端到端测试和识别基线需要准备语音素材、模型与合适的运行设备。

```bash
python test_pipeline_e2e.py
python tests/test_quality_baseline.py
python scripts/benchmark_backend.py
```

</details>

### 质量基准

合成对话用于回归。有代表性的业务录音需另行标注，独立验证。录音、原文、词典和基准快照只保存在本地。

可用 `scripts/make_fixtures.py` 生成样本。标注放在素材同目录，优先按 `<文件名含扩展名>.ref.json` 命名。同名只有一份素材时也支持 `<主文件名>.ref.json`。以下为标注结构示例。

```json
{
  "speakers": [
    {"start_ms": 0, "end_ms": 5200, "spk": "张三", "text": "这一段他说的原话"},
    {"start_ms": 5200, "end_ms": 9000, "spk": "李四", "text": "这一段他说的原话"}
  ],
  "text": "完整正确文本，用于算 CER（可省略）"
}
```

```bash
# 本地 CUDA 回归。完整对照需先准备下方的短插话素材
python tests/test_quality_baseline.py --strict --compare-overlap

# 评测单份，强制本轮识别
python benchmark_quality.py 会议录音.m4a --strict --report 基线.json

# 改完代码后对比
python benchmark_quality.py 会议录音.m4a --strict --report 新.json --compare 基线.json

# 离线复核上次同参数预测
python benchmark_quality.py 会议录音.m4a --strict --no-run
```

基准默认固定本地 Qwen 和 CUDA，忽略机器上的默认引擎。需要对比其他引擎时可指定 `--asr-extra "--asr-engine aed"`。评测直接读取本次转写响应，核对素材、模型和推理设备，在素材旁的 `separated_out/benchmark/` 保留预测。`--no-run` 校验素材、参数、词典和快照内容。用 `--hyp` 明确指定的历史 JSON 若缺少来源记录，会标为未验证，严格模式拒绝。比较报告时还会核对每项指标的有效素材和参考标注。

DER 采用 pyannote.metrics，同时报告 0.25 秒容差和无容差两种结果。CER 对中文按字、英文按词计分，汇总时按参考长度加权。cpWER 需要逐段 `text`，用 SciPy 匹配说话人，漏掉和多出的说话人也计错。每个指标单列有效样本数，未评估项在各条结果的 `missing` 中说明原因。

抢话对照共用一次识别的前后两版文本，检查跨说话人的重复单元数与 cpWER。短插话须与另一人重叠、时长不超过 2.5 秒且不超过 8 个单元。按同一说话人、相交时段和完整文字计分，标点不计。相隔不超过 200 毫秒、都与同一条标注相交的同人碎段可以拼接。同一段内仅在逐字对齐证实标点两侧停顿至少 500 毫秒时才分句计分。一次发言只能命中一次，“不同意”不会命中“同意”。没有重叠短句时召回率留空。

#### 短插话音频回归

首次生成使用 CUDA 和 [Kokoro-82M-v1.1-zh](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh)。在已有 CUDA 版 PyTorch 和 TorchAudio 的环境中准备可选依赖 `kokoro==0.9.4`、`misaki[zh]==0.9.4`。模型目录需有 `config.json`、`kokoro-v1_1-zh.pth`、`voices/zf_001.pt` 和 `voices/zm_010.pt`。生成后可用 `--no-generate` 重复实测，无需再加载合成模型。

```bash
python scripts/make_fixtures.py --only short --kokoro-dir "模型目录"
python tests/test_quality_baseline.py --only short --strict --no-generate --short-separator conv_tasnet_base_libri2mix.pt --short-report .tmp/短插话.json
```

`--short-report` 只写新文件。验证用户级安装时加 `--skill-dir "用户级技能目录/funasr-transcribe"`，该目录需要包含独立管线入口。测试中启用独立复核可直接加 `--short-confirm-aed`。只测试原抢话去重时省略 `--short-separator`。完整 `--compare-overlap` 包含短插话，单跑原长句对照用 `--only overlap --compare-overlap`。

- 同一批语音生成 `short_control.wav`（顺序对照）、`short.wav`（单声道混音）及两份 `.wav.ref.json`。默认放在 `.tmp/fixtures/`，仅使用合成台词，音频、权重和实测结果不入库。
- 抢话、短回复、反对意见各 4 条，覆盖句尾与句中重叠、不同音量和互换发言人。先用两段独立发言确认身份，再按标注时间、有效发声、文件指纹和顺序版重建的波形验证素材。两版均使用 `--no-separate` 跳过背景音乐分离，禁用业务热词和纠错词典。
- 顺序对照至少命中 10/12，不能出现伪重叠或误改。混音至少检出 10 个标注重叠位置。每段检测至少一半需在对应标注内，去重后须覆盖标注重叠时长的一半且不少于 80 毫秒。原去重至少命中 7/12，每类至少 2/4。开启短插话复听后至少命中 11/12，每类至少 3/4，反对意见须 4/4。校对不能丢失原来正确的任何一句，也不能增加按人字错率和重复单元数。这些下限只适用于上述合成回归集。

**复现双男声和运动会对照**

生成与测试使用相同的 `--short-profile`。下列命令在 `.tmp/fixtures/library/` 生成新素材。将两处 `library` 换成表内其他组名即可分别运行，每次报告另取新文件名。

```bash
python scripts/make_fixtures.py --only short --short-profile library --kokoro-dir "模型目录"
python tests/test_quality_baseline.py --only short --short-profile library --strict --no-generate --short-separator conv_tasnet_base_libri2mix.pt --short-confirm-aed --review-short-turns --short-report .tmp/library.json
```

| 原版 | 发音对照 | `voices/` 下所需音色 | 对照处理 |
| --- | --- | --- | --- |
| `library-original` | `library` | `zm_029.pt`、`zm_050.pt` | 保留“知道啦”的台词，将末字从轻声改为清晰的一声读法。裁静音时忽略间隔超过 200 毫秒的孤立弱脉冲。 |
| `sports-original` | `sports` | `zf_038.pt`、`zm_053.pt` | 对单独合成容易带尾音的男声双字回复，附加下文合成。只在预计词界附近有唯一可靠的静音间隔时分开，无法确认时生成失败。 |

各组独立保存，发音对照沿用原台词、音色、增益和混音规则，按实际波形重新计算起止时间。评分不合并“了”和“啦”，也不接受多出的尾字。报告中的 `control_before`、`control` 是同一条顺序音轨复核前后的结果。`before`、`after` 对应同一条混音，`detected_before`、`detected` 列出命中的重叠编号，`overlaps_before`、`overlaps` 保存毫秒区间。比较时须核对音频指纹。

只有启用 `--review-short-turns` 时才允许改动顺序对照，每处改动必须对应一条从漏句变成完整命中的目标。此模式下各组都要求 12/12 个重叠位置命中，复核不得丢失原区间，新补或扩展的区间须分别命中不同标注。默认组和两组发音对照的顺序与混音文字各须命中 12/12 且无跨人重复。两组原版仍按原文字门槛单独评测。

本项目的回归阈值为 DER ≤ 0.25、CER ≤ 0.30。历史合成双人样本曾测得 DER 9.86%、CER 0，检测到 1 处 5.4 秒重叠。该结果只描述对应的测试素材。

### 性能参考

<details>
<summary>CUDA 人声分离、加载策略和批次配置</summary>

启用 `--require-gpu` 时，默认 `htdemucs` 在 Demucs 4.1.0 下使用 FP32 分块合并。保留原训练窗、单次随机平移和 25% 重叠。达到 32 窗时使用 CUDA Graph，前两窗逐值对照原模型。版本不兼容、图校验失败或显存不足时，退出加速进程，用原版 Demucs 在同一 GPU 重试一次。设置 `AV2M_DEMUCS_CUDA=0` 可直接走原版。两条路径共用缓存，比较时请用不同输出目录并加 `--force`。原模型每次随机平移，逐样本对照需在测试中固定相同随机种子。

实际执行分离时，清单的 `runtime.demucs_s` 记录整个分离子进程耗时（含加载、写盘和可能的重试），`demucs_backend` 为 `cuda_graph`、`cuda` 或 `cli`。加速路径另记 `demucs_windows`、`demucs_inference_s`（含归一化和拼接）、`demucs_write_s` 和 `demucs_peak_mib`（分离进程 PyTorch 分配峰值）。本机缓存模型后，可运行 `python tests/test_demucs_cuda.py` 对照原版浮点输出与 PCM16 文件。

CUDA 会议模式下，本地 Qwen + pyannote 在 Demucs 工作期间启动常驻进程。总显存至少 14 GiB、可用至少 10 GiB 时首份预加载两套权重。预加载失败或显存不足时按原顺序加载。全轨防削波与响度处理完成后，pyannote 分离与 Qwen 输入重采样并行。跨块声纹和发言合并确定后，Qwen 最多提前准备一批特征，保持分批顺序与 OOM 拆批逻辑。设置 `AV2M_PIPELINE=0` 可关闭这些重叠调度。

工作模式的 `manifest.json` 或 `--json` 响应记录 `runtime`。预加载耗时 `preload_s` 和重采样耗时 `qwen_audio_s` 与其他阶段重叠。分离期间的进程峰值 `diarization_peak_mib` 包含当时已驻留的 Qwen 权重。识别进程的 PyTorch 峰值不包含独立 Demucs 进程。工作模式下 `minutes` 标明提炼原文与目标稿名，交由 AI 按 meeting-notes-expert 生成纪要。

#### Qwen CUDA 与 pyannote

未启用预加载时，首次加载 Qwen 的时间推迟到 pyannote 分离完成后。已驻留的批处理模型继续复用。对 community-1 的 WeSpeaker ResNet34，同一批内相邻且逐样本相等的波形共用帧特征。池化仍逐个应用原说话人掩码，保留重叠检测和跨块映射。不支持分步提取的模型沿用原始调用。

v2.12 在本地 Qwen + pyannote 模式下，对总显存 ≥14 GiB、可用 ≥5 GiB 的 CUDA 设备启用 FP32 批处理。分割批量为 64，声纹提取每批处理 32 个窗口。标准 10 秒窗口按原采样点边界在 GPU 上展开、重采样，分别应用每位说话人的掩码。跨块声纹按长度分组，每批最多 16 段，去均值、卷积边界和池化均按各段有效长度处理。模型不兼容或显存不足时退回原路径。固定原批量复核时，可传 `--asr-extra=--no-pyannote-batch --force`。

清单中 `cuda_windows` 表示实际使用批处理的窗口数，`embedded_turns` 与 `turn_batches` 分别表示跨块声纹片段和批次数。`diarization_s` 包含模型加载、分割、声纹、聚类及跨块匹配，`diarization_peak_mib` 为开始本次识别任务至分离结束时 PyTorch 的峰值分配量，含已驻留权重。整卡占用请另看 GPU 采样。

Qwen 保留 BF16 和贪心解码，每步只保存选中词的对数概率。默认在模型加载后读取可用显存，按发言时长排序，限制批内最长段时长乘以段数。结果按原始下标还原，断点记录批次顺序的摘要。显存不足时递归拆批，单段放不下会报错。

| 加载后显存条件（从上往下匹配） | 最多段数 | 每批填充后时长预算 |
| --- | ---: | ---: |
| 总量 ≥ 14 GiB 且可用 ≥ 8 GiB | 64 | 448 秒 |
| 可用 ≥ 6 GiB | 32 | 320 秒 |
| 可用 ≥ 3 GiB | 16 | 160 秒 |
| 其余 CUDA 设备 | 8 | 80 秒 |

单段超预算仍独立处理。手动指定正整数 `--asr-extra "--batch-size 4"` 时按原顺序固定分批，取消自动时长预算。排查质量差异可同时加 `--no-shared-frames`，对已处理的素材另加主管线参数 `--force`。不同批次形状可能带来浮点差异。已有完整转写缓存仍可复用。

在 `manifest.json` 的 `items[].runtime` 查看设备、实际最大批量、批次数、共享帧省去的重复窗口数、分离与识别耗时以及 PyTorch 峰值显存。缓存命中时可能保留原推理统计，实测需确认 `asr` 为 `inference`。

</details>

<details>
<summary>复跑长会议、历史耗时与显存记录</summary>

#### 复跑带标注的长会议

准备 `.tmp/fixtures/dialog.wav` 和对应的 `.wav.ref.json` 后，在具备本地模型、CUDA 和 nvidia-smi 的环境执行。每次使用新目录，`--root` 可指定另一版本的代码目录。

```bash
python scripts/benchmark_asr.py .tmp/bench-before --root "旧版本目录"
python scripts/benchmark_asr.py .tmp/bench-after
python scripts/benchmark_asr.py --compare .tmp/bench-before .tmp/bench-after
```

默认重排并复用 4 句双人合成语音 48 轮，覆盖 900 秒分块与 30 秒重叠窗口。两版均强制重新推理，纯净语音跳过 Demucs，保留噪声门、说话人分离、转写与 Word 输出。`report.json` 的 `wall_s` 是管线进程启动到退出的墙钟耗时，`transcription_s` 是从发言块就绪到转写完成的耗时，包含切片和收尾。进程内显存取 PyTorch 峰值分配量，整卡用量由 nvidia-smi 每 100 ms 采样，包含桌面和其他程序。核对输入 SHA-256、CER、DER、人数和逐段文字、起止时间、说话人的联合摘要 `digest`。重复合成内容的结果不能直接外推到现场录音。

`--compare` 对标点也做严格比较。即使 CER 和 DER 不变，摘要不同仍返回非零，便于复查。

RTX 5070 Ti 16 GB，Windows，PyTorch 2.14.1+cu130。24 分 44 秒合成双人会议，同一机器各跑 3 次，取各项中位数。

| 指标 | v2.10.0 | v2.11.0 |
| --- | ---: | ---: |
| 启动至 Word 出稿并退出 | 47.986 秒 | 30.419 秒 |
| 发言块就绪至转写完成 | 12.407 秒 | 3.691 秒 |
| PyTorch 峰值分配 | 5,567.9 MiB | 7,281.8 MiB |
| 整卡采样峰值 | 8,169 MiB | 10,179 MiB |
| CER / DER | 0% / 9.84% | 0% / 9.84% |

两版 192 段文字、标点、起止时间与说话人一致。另用 `--cycles 27 --extra="--merge-gap 1800"` 各跑一次，90 段中有 3 段增减逗号，严格比较未通过，去标点文字、起止时间和说话人一致。使用固定 8 段并关闭声纹帧共享后，这组也复现了原版正文。

#### 历史参考

以下是此前版本在 RTX 5070 Ti 16 GB 上处理 28 分钟中文会议的耗时。

| 环节 | 耗时 |
| --- | --- |
| 人声分离（Demucs） | 约 1 分钟 |
| 说话人分离（pyannote） | 约 40 秒 |
| 识别（Qwen3-ASR） | 约 87 秒 |
| 全流程 | 约 4 分钟 |

在 RTX 4060 8 GB 上的历史测试中，识别、分离、字幕、RTTM、ITN、声纹库全部可用。不开情绪时完整管线峰值 4.9 至 6.2 GB。开启 `--emotion` 后，emotion2vec 整段推理显存随时长线性上涨，开情绪后峰值升到 7.7GB 只余 0.28GB，10 分钟音频单独跑就 OOM，当次测试中 5 分钟以内可完成。超限时打 warn 跳过情绪标注，转写不受影响。

</details>

## 设计要点

- **音频处理**　FFmpeg 拆轨，Demucs 分离人声，`agate` 噪声门抑制静音段的分离伪影。切分长段时在理想切点前后 50 毫秒内寻找低能量位置，减少半个词被截断的情况。
- **说话人分段**　跨块优先用声纹匹配，声纹不可用时才按时间重合判断。pyannote 分块最短 30 秒。`--vad auto` 按用途选择，分离链路使用 FSMN，单人长音频分段可走 FireRedVAD。
- **显存控制**　AED 使用分块注意力、按时长分批和显存不足后的拆批重试。Qwen 保留每一步选中词的对数概率，同时限制批次的填充时长。
- **批量续跑**　任务按分段边界和识别参数识别可复用进度。常驻进程复用已加载的模型，异常时可回退到逐文件执行。清除中间件后无法继续复用对应缓存。
- **音频解码**　引擎可用 soundfile 预载波形并将数组传给处理器，减少对 torchcodec 解码路径的依赖。

## 已知限制

- 多人抢话、极短应答和相似声线可能导致错误归属。重叠标记无法恢复丢失的声音，关键结论和分工请结合录音复核。
- 非中文素材的字幕时间戳可能存在偏移，尤其是在多语言对齐不可用时。
- FireRedASR2-AED 需单独准备模型与代码。WeTextProcessing 不可用时，中文数字转换可回退到内置规则。
- 缺少纪要技能时仍能交付原文 Word。新纪要的完整排版、结构化导出和内容核对需要匹配版本的独立技能。
- 自动校验能发现结构和部分溯源问题。判断真实识别质量需要带参考标注的素材。
