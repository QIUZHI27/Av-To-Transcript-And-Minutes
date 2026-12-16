# Av-To-Transcript-And-Minutes

把音视频转成可用的文本底稿：拆轨、人声分离、说话人分离、识别、字幕、规范排版，一条命令跑完。

默认全离线，模型本地运行，不需要 API 密钥（首次运行下载模型除外）。也可以只把识别环节交给云端 ASR，说话人分离始终留在本地。

```
视频 / 音频（mp4 / mkv / mp3 / m4a / wav / …）
      │
      ├─ ① 拆轨            无声视频 + 完整音轨（无损 copy，FFmpeg）
      ├─ ② 人声分离        人声.wav + 背景音.wav（Demucs htdemucs，GPU）
      ├─ ③ 噪声门清理      人声_转写用.wav（消除分离伪影，保 VAD 可用）
      ├─ ④ 说话人分离+识别  Qwen3-ASR / FireRedASR2-AED / 云端 × pyannote / cam++
      └─ ⑤ 组稿与排版      转写文稿（普通）或会议原文（带时间戳与说话人）→ 规范 docx
```

管线不生成纪要。它产出带 `[分:秒] 说话人N：` 标签的会议原文，再由会话内 AI 按 [meeting-notes-expert](https://github.com/ADC1920/meeting-notes-expert) 模板提炼。确定性工作留给脚本，理解性工作交给 AI。

```bash
python av_to_transcript_and_minutes.py <视频/音频文件或文件夹> [-o 输出目录] [--meeting] [--srt] …
```

v2.18.0 ｜ Windows / Linux / macOS ｜ Python 3.10+ ｜ FFmpeg 需在 PATH

## Windows 本地使用

双击根目录的 **会议转写.cmd** 选择音视频，或把文件、文件夹拖到脚本上。多选时按输出目录分组，同组文件在一个进程内依次处理，复用 Qwen 模型。只处理所选文件，单个失败后继续。显式拖入目录才扫描目录。

桌面入口默认用 `--docx-only`，只向素材旁的 `separated_out` 交付原文 Word。每份素材使用独立临时目录，交付后自动清理音轨、识别 JSON、排版底稿等文件，不写日志或清单。旧文件保留，同名另存。原文由项目内置的 Word 工具生成，保留时间戳、说话人和发言内容。

用户指定总结稿或纪要时，Agent 阅读原文后撰写并审核，根据内容决定标题层级、重点、列表和表格。短结论可以直接成段，对照数据可用表格，不强制套用章节。桌面入口本身只转写，不调用模型代写附稿。

- 原文、总结及纪要的页面底部仅居中显示动态页码 `-n-`。安装 meeting-notes-expert v1.27.0 或更高版本可默认使用听脑风格，Markdown 附稿按底稿文件名前缀“总结”或“纪要”及内容自动选择技能版式。总结可用 `> ` 标出概要，用 `## [03:20] 议题` 生成可跳转的章节速览，纪要用原生章节及议题标题。技能缺失或尚无版式模块时保留本地基础版式。原文按字面排版，已排好的 DOCX 照原样交付。
- 已有原文时，Agent 可直接制作 Word，也可在临时目录写好底稿后运行 `python tools/word_layout.py "临时目录/总结-主题-日期.md" -o "交付目录"`。只生成附稿，无需重新识别。核验后清理 Agent 创建的临时底稿，保留用户提供的文件。
- 已有附稿时，单文件 `--docx-only` 命令可加 `--companion-docx "总结-主题-日期.docx"` 原样发布定稿，或加 `--companion-md "纪要-主题-日期.md"` 将指定底稿转成 Word。两项互斥，程序不会自动挑选附近文件。
- 内置工具支持 UTF-8 底稿中的 `#` 至 `####` 标题、`**重点**`、`- 列表`、`> 提示` 和首尾带竖线的表格（分隔行每列至少三个短横线）。更复杂的版式由 Agent 直接制作 DOCX。附稿结构标记不会用于解释转写原话。

仅交付模式不保留可复用的识别缓存，再跑将重新推理。开发、字幕、缓存续跑和 MCP 仍可使用不带 `--docx-only` 的工作模式。

- 会议入口强制检查 CUDA。命令行可传 `--require-gpu` 或设置 `AV2M_REQUIRE_GPU=1`。未启用保护时保留原有设备选择行为。
- 入口对音频启用 `--auto-separate`，20 ms 帧的 90% 与 10% 分位电平相差至少 35 dB 时跳过 Demucs。这个启发式判断不能区分背景音乐和人声。含音乐的素材建议直接用命令行默认分离，纯人声可显式用 `--no-separate`。视频在自动模式下仍做人声分离。
- 启用 `--require-gpu` 时，默认 `htdemucs` 在 Demucs 4.1.0 下使用 FP32 分块合并。保留原训练窗、单次随机平移和 25% 重叠。达到 32 窗时使用 CUDA Graph，前两窗逐值对照原模型。版本不兼容、图校验失败或显存不足时，退出加速进程，用原版 Demucs 在同一 GPU 重试一次。设置 `AV2M_DEMUCS_CUDA=0` 可直接走原版。两条路径共用缓存，比较时请用不同输出目录并加 `--force`。原模型每次随机平移，逐样本对照需在测试中固定相同随机种子。
- 实际执行分离时，清单的 `runtime.demucs_s` 记录整个分离子进程耗时（含加载、写盘和可能的重试），`demucs_backend` 为 `cuda_graph`、`cuda` 或 `cli`。加速路径另记 `demucs_windows`、`demucs_inference_s`（含归一化和拼接）、`demucs_write_s` 和 `demucs_peak_mib`（分离进程 PyTorch 分配峰值）。本机缓存模型后，可运行 `python tests/test_demucs_cuda.py` 对照原版浮点输出与 PCM16 文件。
- CUDA 会议模式下，本地 Qwen + pyannote 在 Demucs 工作期间启动常驻进程。总显存至少 14 GiB、可用至少 10 GiB 时首份预加载两套权重。预加载失败或显存不足时按原顺序加载。全轨防削波与响度处理完成后，pyannote 分离与 Qwen 输入重采样并行。跨块声纹和发言合并确定后，Qwen 最多提前准备一批特征，保持分批顺序与 OOM 拆批逻辑。设置 `AV2M_PIPELINE=0` 可关闭这些重叠调度。
- 工作模式的 `manifest.json` 或 `--json` 响应记录 `runtime`。预加载耗时 `preload_s` 和重采样耗时 `qwen_audio_s` 与其他阶段重叠。分离期间的进程峰值 `diarization_peak_mib` 包含当时已驻留的 Qwen 权重。识别进程的 PyTorch 峰值不包含独立 Demucs 进程。工作模式下 `minutes` 标明提炼原文与目标稿名，交由 AI 按 meeting-notes-expert 生成纪要。
- `--flat` 另存 Word 和请求的字幕或说话人日志，保留工作目录及 Markdown。`--clean` 可清理可重建中间件。已有成稿手工修改后，建议改用新的输出目录。`--force` 会覆盖工作目录中的成稿。
- 普通 `--replace` 和词典中的显式替换可从原始识别缓存重出稿，原始 JSON 仍保留识别文本。配合 `--asr-extra` 或 `--replace-save` 时沿用引擎内纠错。`--max-line` 最小值为 8。跨字幕边界的长词可能需要人工复核。

复现本机的可选依赖组合可运行以下命令。AED 还需要本机 FireRedASR2S 源码与模型，MCP 服务需单独配置。

~~~powershell
uv sync --locked --python 3.12 --extra mcp --extra aed --extra fuzzy
.\.venv\Scripts\python.exe av_to_transcript_and_minutes.py "录音.wav" --meeting --require-gpu --auto-separate --docx-only
~~~

## 核心能力

### 识别引擎四选一

| 引擎 | 说明 |
| --- | --- |
| `qwen` | Qwen3-ASR-1.7B，默认，多语言 |
| `aed` | FireRedASR2-AED，中英粤更准，带显存优化补丁 |
| `auto` | 按 `--language` 路由，中英粤走 AED，其余走 Qwen；`--dialect` 声明方言时改走 Qwen |
| `cloud` | 阿里云百炼，免显存；`--cloud-model auto` 有公网 URL 走 filetrans，否则回落 message |

换引擎自动重转，不复用旧缓存。

### 说话人分离双引擎

`pyannote` 用 community-1 分割模型，原生处理重叠语音，会议场景默认；`campp` 走 VAD + cam++ 声纹聚类，轻量，单人访谈够用。`--diarize-engine auto` 在会议模式探测 pyannote，未安装时回落 campp 并提示。

- 人数约束：`--num-speakers` 最准，`--min-speakers` / `--max-speakers` 兜底
- 长素材分块：超过 15 分钟自动分块（`--pyannote-chunk-s`，0 关闭），块间 30 秒重叠，跨块用声纹合并标签，内存峰值只与块长相关
- 重叠语音不强行归属：区间单列进 `overlaps` 字段
- 声纹库 `--speaker-db` 跨文件复用身份，两条分离路线都支持
- 双人分声道素材加 `--split-channels`，声道号直接当说话人

### 字幕与说话人日志

`--srt` 出 SRT，`--vtt` 出 WebVTT（两者共用一次对齐，可同时开），`--rttm` 出标准 RTTM（pyannote.metrics / meeteval / dscore 直接读）。

字幕对齐后端 `--align-engine auto|fa-zh|native`。`native` 指向 Qwen3-ForcedAligner-0.6B，多语言，比中文专用的 fa-zh 覆盖面广。该 checkpoint 的权重前缀与 hidden size 和 transformers 的 Qwen3ASR 实现不匹配，需要官方 `qwen-asr` 包才能加载；加载失败后自动回落 fa-zh，不报错。非中文素材用 fa-zh 时间戳仍会偏。

字幕可读性三项兜底：超长且无标点的识别结果按字数硬切（切点优先退到软标点或空格）；`--min-dur` 默认 700ms 补足过短展示时间；`--max-cps` 默认 12 字每秒限制阅读速度，且不越过下一条字幕起点。

字幕参数不进缓存键。先跑转写、事后加 `--srt` 只补一遍对齐，不重跑识别。

### 专名质量

根目录放 `hotwords.txt`（热词，每行一个）与 `replace_dict.txt`（纠错词典，每行 `错=>对`）即自动加载，无需参数。热词走识别阶段偏置，词典走识别后确定性替换，热词变化会重新识别，普通替换变化只需重出稿。

`--replace` 做临时确定性替换，`--replace-save` 把本次条目合并写回词典，专名修正可跨次积累。同音异字可配 `--asr-extra "--fuzzy"` 启用拼音模糊匹配（需 pypinyin 与 rapidfuzz）。模板见 `*.example.txt`。

`--itn` 中文逆文本正则化（三百二十万元转成 320万元），`--itn-backend auto|wtp|legacy` 选后端，装了 WeTextProcessing 就走它，否则用零依赖自写规则。

### 批量、续跑与可观测

- 输入文件夹时递归处理所有音视频；单个失败只计一次并继续，收尾退出码非零
- 转写结果按识别参数缓存，改姓名和普通纠错只重新出稿，字幕参数变化只重新对齐
- 长音频分批转写，每批完成即原子落盘，中途 OOM 或断电后重跑只补未完成批（`--asr-extra "--no-resume"` 关闭）
- 批量时拉起常驻转写子进程，主引擎只加载一次；worker 异常自动回退逐文件子进程
- `--watch DIR` 目录监视，发现新素材（大小稳定后）自动跑完整管线
- `--log` 落 `run.log`，`manifest.json` 记录每个素材的参数、耗时、状态与实际产物
- 会议原文里置信度低于 `--low-conf-mark`（默认 0.6）的段落行尾加【待校对】，`--no-conf-mark` 关闭
- 碎段外语兜底默认开启：两人对谈被切成大量 0.3 秒级碎片时，碎段单独送识别会缺上下文、把「嗯」「啊」输出成韩文/日文/越南文/泰文，这些短段统一改写为「嗯。」，时间轴占位保留
- **会议原文默认输出可读版**：原始转写是「一句一块」，1 小时 52 分素材实测 1017 块里 25% 是「嗯。」「那么。」这类碎块。成稿改为按发言块组织——同一人 2.5 秒内的相邻块合并、极短异人应答内联成 `〔王总：嗯〕` 保留归属、纯语气与外语幻觉块丢弃、超过 200 字按句切段。实测 412 块压到 123 块（−70%），字数减 21%。加 `--raw-transcript` 保留逐句粒度回查原始识别结果
- 长素材时间戳带小时位（`[1:52:09]`），避免 2 小时素材印成 `[112:09]` 换算不出第几小时；下游 `speaker_timeline.py` 与纪要校验器两种形态都认
- `--clean` 删中间件只留成稿，`--flat` 把成稿平铺到素材目录

### 其他

`--emotion` 出 8 类情绪打分（不做事音频事件检测）；`--denoise` 转写前 ZipEnhancer 降噪，仅对真实含 BGM 或强噪的素材有益；`--no-diarize` 单人素材跳过分离；`--no-separate` 纯人声素材跳过 Demucs；响度自适应仅在峰值低于 -6 dBFS 且语音段 RMS 低于 -30 dBFS 时做 EBU R128 归一化，正常录音不动。

## 快速开始

### 环境

```bash
# 系统依赖：FFmpeg 须在 PATH
winget install ffmpeg          # Windows
# apt install ffmpeg          # Linux
# brew install ffmpeg         # macOS

# Python 依赖（推荐 uv，按 uv.lock 装出可复现版本）
uv sync

# 不想装 uv 时
pip install -r requirements.txt
```

GPU 加速先按 https://pytorch.org 装对应 CUDA 版本的 torch。依赖需走 CUDA 索引，PyPI 上的同名包是 CPU 版，装上去会静默退化为 CPU，转写慢十倍且 AED 时间戳失效。

### 模型

首次运行自动下载，也可以手动拉取：

| 用途 | 模型 | 来源 |
| --- | --- | --- |
| 识别 | Qwen3-ASR-1.7B | ModelScope `Qwen/Qwen3-ASR-1.7B-hf` |
| 说话人分离（会议） | pyannote community-1 | ModelScope `pyannote/speaker-diarization-community-1` |
| 说话人分离（轻量） | fsmn-vad + cam++ | 随 FunASR 下载 |
| 人声分离 | htdemucs | 随 Demucs 下载 |
| 多语言字幕对齐（可选） | Qwen3-ForcedAligner-0.6B | ModelScope `Qwen/Qwen3-ForcedAligner-0.6B` |

pyannote 官方模型在 HuggingFace 是门控资源，ModelScope 有官方镜像且无需申请：

```bash
python -c "from modelscope import snapshot_download; snapshot_download('pyannote/speaker-diarization-community-1')"
```

### 跑起来

```bash
# 普通音视频 → 转写文稿
python av_to_transcript_and_minutes.py 我的视频.mp4

# 会议录音 → 会议原文（时间戳 + 说话人标签）
python av_to_transcript_and_minutes.py 会议录音.m4a --meeting

# 批量 + 字幕 + 人名 + 热词
python av_to_transcript_and_minutes.py ./素材目录 --meeting --srt \
    --names "0=张三,1=李四" --hotwords "产品名,行业术语"
```

### 无 GPU 或不想跑本地识别

识别交给云端，本地只留 VAD 与声纹聚类：

```bash
uv sync --extra cloud
setx DASHSCOPE_API_KEY "sk-xxx"       # Linux/macOS 用 export
setx ASR_ENGINE "cloud"               # 之后不带 --asr-engine 也默认走云端
python av_to_transcript_and_minutes.py 会议录音.m4a --meeting
```

`ASR_ENGINE` 只改本机默认值，仓库默认仍是离线的 `qwen`。`filetrans` 子模型只接受公网 URL，本地文件用 `scripts/oss_upload_bridge.py` 压缩上传并生成签名 URL，凭据只从环境变量读取。

云端默认 `message` 子模型**整段上传**：一次会议音频只发一次请求，本地只跑说话人分离拿时间边界，
再把云端返回的词级时间戳回填到各发言块。实测 63 分钟音频一次调用完整返回，253 个发言块只需 1 次请求
（旧行为是逐段上传，几千段就是几千次往返）。`--cloud-chunked` 可强制改回逐段；
整文件结果未覆盖到音频末尾时程序会自动回退逐段，不会静默交出半份稿子。

云端路径的 `lines` 按**云端句子**粒度输出（每条带 `sentence:true`），起止是真实开口时间而非含静音的
分离块边界。同一人长发言因此不再被 `--max-unit` 切成 60 秒一大块，会议原文的定位精度与可读性同时提升。

## 常用参数

| 参数 | 说明 |
| --- | --- |
| `--meeting` | 产出会议原文而非普通转写文稿 |
| `--raw-transcript` | 保留逐句粒度、语气词和独立应答，跳过抢话校对。旧缓存没有保留清洗前的文字时，需要加 `--force` 重新识别才能回查 |
| `--also-file 文件` | 与 `--docx-only` 同用，可重复传入选中的文件。多文件模式不接收单份附稿或 `--include-transcript` |
| `--reconcile-overlap` | 实验性中文会议抢话校对，默认关闭。需 CUDA、本地识别、`--meeting` 和 pyannote，不支持分声道 |
| `--no-diarize` | 单人素材跳过说话人分离，与 `--meeting` 互斥 |
| `-o` / `--output` | 输出目录，默认输入旁 `separated_out/` |
| `--asr-engine qwen\|aed\|auto\|cloud` | 识别引擎 |
| `--asr-extra "--batch-size 8 --no-shared-frames"` | Qwen 以原顺序固定每批 8 段，同时关闭 pyannote 声纹帧共享，供复核 |
| `--asr-extra=--no-pyannote-batch` | 仅关闭 v2.12 的 pyannote GPU 批处理，保留 v2.11 的声纹帧共享与 Qwen 自动批量 |
| `--diarize-engine auto\|pyannote\|campp` | 说话人分离引擎 |
| `--num-speakers` / `--min-speakers` / `--max-speakers` | 人数约束（pyannote） |
| `--pyannote-chunk-s` / `--pyannote-overlap-s` | 分块时长与块间重叠，默认 900 / 30 秒 |
| `--srt` / `--vtt` / `--rttm` | 字幕与说话人日志（共用一次对齐） |
| `--align-engine auto\|fa-zh\|native` | 字幕对齐后端 |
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
| `--asr-extra "--no-resume"` | 关闭引擎层分批转写的断点续跑 |
| `--emotion` | 8 类情绪打分 |
| `--denoise` | ZipEnhancer 降噪 |
| `--vad auto\|fsmn\|firered` | VAD 后端，`auto` 按用途选 |
| `--language` / `--dialect` | 强制语言 / 声明方言 |
| `--asr-extra "--fuzzy --min-seg 300"` | 其余引擎参数原样透传，变更后自动重转 |
| `--asr-extra "--rescue-short"` | 碎段扩边确认（默认关）：区分真静音与有人说话，不改写文本 |
| `--demucs-model` | 分离模型，换模型自动重跑 |
| `--no-separate` / `--no-asr` | 跳过人声分离 / 只拆轨与分离 |
| `--watch DIR` | 目录监视 |
| `--clean` / `--flat` | 清中间件 / 平铺成稿 |
| `--docx-only` / `--companion-docx` / `--companion-md` | 仅交付原文 Word，可从 Word 定稿或 Markdown 底稿附带一份指定的总结稿或纪要 Word |
| `--log` / `--verbose` | 落运行日志 / 实时透传子进程输出 |
| `--json` | 结果打成单个 JSON 到 stdout（进度走 stderr），供 agent 与脚本消费；退出码固定五档 |
| `--force` | 重跑已处理素材 |

完整参数见 `python av_to_transcript_and_minutes.py --help`。

## 产物

每个输入在输出目录下生成同名子目录：

| 文件 | 说明 |
| --- | --- |
| `无声视频.mp4` / `完整音轨.m4a` | 拆轨产物（仅视频输入） |
| `人声.wav` / `背景音.wav` | Demucs 分离结果 |
| `人声_转写用.wav` | 噪声门清理后供转写的版本 |
| `转写结果*.json` | 结构化结果（分段、文本、时间戳、置信度、情绪），按参数指纹缓存 |
| `转写文稿-<名>.md/.docx` | 普通模式成稿 |
| `会议原文-<名>.md/.docx` | 会议模式成稿，只含逐条发言本体 |
| `会议原文-<名>.srt/.vtt/.rttm` | 字幕与说话人日志 |
| `manifest.json` | 本次批量的运行记录：顶层参数、总耗时、汇总计数，每个素材的状态、耗时与产物清单，只列实际存在的文件 |

会议原文只放逐条发言，不带发言概览等统计块（2026-12-07 起）。段数、占比、重叠时长属于分析结论，混在逐字原文里会被当成原文引用；需要时单独统计，不进成稿。

**成稿命名（2026-12-07 起）**：加 `--topic "主题"` 时产出 `原文-<主题>-<日期>` / `转写-<主题>-<日期>`，日期取录音文件名里的 8 位录制日（取不到用文件修改日期）；不加 `--topic` 沿用 `会议原文-<录音名>`。纪要由会话内 AI 按同一主题命名 `纪要-<主题>-<日期>.docx`。主题里的路径分隔符会被替换成下划线——它直接拼进文件名。

会议原文按「发言块」组织，不是逐句罗列：

- 同一发言人、间隔 2.5 秒内的连续语句合并成一块，只有说话人真正换人才起新行
- 极短应答（≤8 字、≤2.5 秒、说完且无内部停顿）内联进前一段，形如 `〔王总：嗯。〕`——保留归属，不打断主线
- 过滤纯语气块和已知的外语应答音。保留 `ERP`、`OK`、好、对及含外语专名的长句。校对标记跟随原始段号，同文异人不会相互影响
- 时间戳超过 1 小时自动带小时位（`1:52:09`），1 小时内保持 `52:09`
- 单个发言块超过 200 字按句切段，续段不带时间戳前缀

要试用抢话校对，可运行以下命令。

```bash
python av_to_transcript_and_minutes.py 录音.wav --meeting --asr-engine qwen --diarize-engine pyannote --reconcile-overlap
```

程序只给重叠发言做 fa-zh 逐字对齐。两路连续相同的中文超过 8 字、字时段重合、独占时间轴在两路上均有至少 80% 的有效发音时长指向同一人时，才考虑删去另一人的完整重复分句。短应答、检测到的反对意见、某人仅有的发言及证据不足的片段均保留。它不能补回识别遗漏的声音。实际会议请抽听复核。

开关使用独立识别缓存。只调整可读稿和相应的逐段响应，保留原始分离、重叠区间、字幕和 RTTM。`--json --include-transcript` 结果里的变更行带有 `unreviewed_text`，可回看处理前的内容。

自动编号与发言块合并不改变 `[mm:ss] 名字：文本` 这个首行形态，纪要提炼链路（`meeting-notes-expert`）与 `tools/speaker_timeline.py` 都按它解析，无需改动。

管线收尾时，若同目录已有 `会议纪要-<stem>.md/.docx`，自动导出结构化 JSON 并跑校验。也可单独调用：

```bash
python tools/minutes_quality.py 会议纪要-x.docx --export --check --source 会议原文-x.md
```

导出结构为 schema_version 2，关键字段：

- `action_items[]`：`task` / `owner` / `due` / `priority` / `status` / `strength`（软性承诺）/ `source`（原文锚点）。**会议类新稿（2026-12-07 起）不再有待办节，该字段为空数组**；分工写进「会议内容」的叙述句。历史稿与复盘／分层骨架仍正常导出。
- `decisions[]`：`{text, source}` 对象数组；`decision_texts[]` 保留纯文本形态供旧消费方使用
- `document_status`：`complete` / `degraded` / `failed`，与 `processing_warnings[]` 一起下发，不必翻日志判断这份纪要残不残

### 交付稿清洗（出处 + 逐字原话）

`meeting-notes-expert` 要求待办备注写「出处：00:35 张三」、决策条目可带锚点，正文还鼓励留逐字引文作为「读过会」的证据。这些对校验有用，但交付给读者的稿子不需要。清洗放在校验之后、交付之前。

**已挂进管线收尾，不需要每次手工跑**：`handle_minutes_sidecars` 在跑完纪校验后会调 `_clean_delivered_minutes`，同目录的 `会议纪要-*.docx` 自动清洗，日志出现 `[纪要清洗]` 行。手工调用仍然可用：

```bash
python tools/strip_minutes_sources.py 纪要-终.docx            # 就地清洗
python tools/strip_minutes_sources.py 纪要-终.docx 交付.docx   # 另存
python tools/strip_minutes_sources.py 纪要-终.docx --check     # 只报告，有问题退出码 1
python tools/strip_minutes_sources.py --selftest
```

两类动作性质不同：

| 动作 | 对象 | 处理 |
| --- | --- | --- |
| 自动剥离 | 决策句末「（出处：…）」、待办备注「出处：…；」前缀 | 直接删。段内加粗与表格版式不动（run 级替换，不重建段落） |
| 只报不改 | 长度 ≥20 字的「…」逐字原话 | 告警并列出原文，由写稿人改写为书面总结 |

**长引文为什么只报不改**：把口语原话改写成总结属于语义判断，脚本做不了——删掉引号会留下病句，机械替换必然歪曲原意。阈值定 20 字的依据是：术语强调（「绩效」「绩效奖金」）都在 5 字内，短引文多为短语引用，20 字以上必定是成句口语。

### 纪要文体：一事一说

纪要是给参会人**加强记忆**用的，不是会议过程记录。同一件事只讲一次，是最容易返工的地方——「会议结论」「关键决策」「会议内容」三节各写一遍同一结论，读起来像三份稿子拼在一起。

实测 111 分钟素材首版 4300 字（5 页），去重后 1943 字（4 页），信息一条没少。

各节职责边界：

| 节 | 只答什么 |
| --- | --- |
| 会议结论 | 最终定了哪几件事 + 前提，两到三句 |
| 关键决策 | 定了什么，肯定句式，一条一事 |
| 会议内容 | 为什么这么定、口径与数字怎么来的、示例 |
| 待定与开放问题 | 真未决的、卡在哪 |
| 风险与顾虑 | 真风险与顾虑 |

**判据**：拆开决策节与内容节，同一句话不应在两处出现。任务索引不算重复——待办写「设计 20% 扣减名目」，待定写「名目尚未形成」，各管一件事。

**成稿目标**：正文约 2000 字量级、4 页内。超了先回去查跨节重复，不要靠删信息压长度。

去重有工具可查，已挂进管线收尾（`[纪要去重]` 日志行）：

```bash
python tools/check_minutes_dup.py 纪要.docx          # 报告跨节重复
python tools/check_minutes_dup.py 纪要.docx --strict  # 有重复即退出码 1
python tools/check_minutes_dup.py --selftest
```

判据是句子级字符 trigram 的 containment：重复叙述的典型形态是「决策句是内容句的子集」，containment 接近 1.0；换了主谓的同义改写（「成立」→「设立」）约 0.4，不判重复——读者不会觉得读了两遍。工具只管机检，删哪一处仍需人判断（保留更靠前的一节）。

**md 稿不动**：工作子目录里的 `会议纪要-*.md` 是校验器的输入，剥了出处会让数字与责任归属溯源全部失效，所以清洗只作用于落在素材目录的交付 docx。

### 缓存与中间件清理

`separated_out/<stem>/` 下每份素材会留 `人声.wav`（111 分钟约 1.2 GB）与 `转写结果_*.json`。这些是「命中缓存不重转」的载体，但此前只有显式 `--clean` 才清，批量跑几十个素材就是几十 GB 堆积。

淘汰只影响重跑成本，不影响正确性——缓存键已含源文件指纹，删掉后重跑会重新识别，结果一致。**成稿永不删**（可删清单是文件名白名单）。

```bash
# 启动时先清理再转写
python av_to_transcript_and_minutes.py 素材/ --cache-max-age 30
python av_to_transcript_and_minutes.py 素材/ --cache-max-size 20G

# 只清缓存不转写
python av_to_transcript_and_minutes.py -o out/ --prune-cache --cache-max-size 20G

# 单独调用工具（支持 --dry-run）
python tools/prune_cache.py out/ --max-age 7 --dry-run
```

两条淘汰轴取并集：年龄按「目录内最新文件」判，容量按「整目录最旧优先」删——同一素材的音频与 JSON 不会被拆成一半留一半。

MCP 每次新投递时保留最近 50 个已结束任务（`AV2M_JOBS_KEEP` 可调）。排队中、运行中、归属不明和含额外文件的目录不会被删除。已结束任务的 `run.log` 超过 2 MiB 时只留尾部（`AV2M_LOG_MAX_BYTES` 可调）。任务快照含全文，会随任务清理，输出目录里的成稿保留。

视频拆轨需要两个输出时，FFmpeg 只打开一次源文件。拆轨、转码、分声道和噪声门先写临时文件，命令成功且各输出非空后再逐个替换正式文件。缓存清理同时识别带来源标记的 `source-*/<素材名>/` 隔离目录。在有来源标记的目录内，超过 24 小时的 `.av-media-*` 暂存文件才参与原有年龄和容量判定。

## 工具层

| 工具 | 用途 |
| --- | --- |
| `tools/speaker_timeline.py` | 转写结果 JSON 或会议原文 docx 渲染成说话人泳道图 HTML 片段，也可改用 `--rttm` 作数据源 |
| `tools/meeting_index.py` | 跨会议检索，SQLite FTS5，`add` / `search` / `stats` / `open` |
| `tools/prune_cache.py` | 清理输出目录的转写缓存与中间音频，按年龄/容量淘汰，不碰成稿 |
| `tools/minutes_quality.py` | 纪要结构化导出 + 技能自带校验器，一个入口 |
| `tools/minutes_eval.py` | 纪要质量评测门禁：编造数字、数字与责任人溯源率、必填节齐全度 |
| `tools/strip_minutes_sources.py` | 纪要交付稿清洗：自动剥出处标注、检出逐字原话；管线收尾已自动调用 |
| `tools/check_minutes_dup.py` | 纪要跨节重复检测：同一件事不在几节各写一遍；管线收尾已自动调用 |
| `tools/mcp_server.py` | MCP 工具服务（stdio），job 语义 |

```bash
# 泳道图（转写结果 JSON 或会议原文 docx；也可 --rttm 指定日志）
python tools/speaker_timeline.py out/会议原文-x.json -o 时间轴.html

# 跨会议检索（索引落 ~/.av2m/meetings.db，AV2M_INDEX 可覆盖）
python tools/meeting_index.py add out/
python tools/meeting_index.py search 胚布 白配检测 --speaker 张三

# 查未完成行动项（跨会跟踪；纪要索引后自动建表）
python tools/meeting_index.py open --owner 张三
python tools/meeting_index.py open --topic 结算改版 --since 2026-10-01

# 纪要质量门禁，不达标退出码 1
python tools/minutes_eval.py 会议纪要-x.md --source 会议原文-x.md --gate

# MCP 服务（uv sync --extra mcp）
python tools/mcp_server.py
```

跨会议检索按三字滑窗建索引，三字及以上的词走 FTS5，一到两个字走 LIKE 字面匹配。索引识别 `[mm:ss]` 和 `[h:mm:ss]`，无时间戳的续段归入上一位发言人。每份文件在独立事务中更新。旧索引中未改动的长会议原文需执行一次 `python tools/meeting_index.py add <原目录> --force` 才能补齐之前漏掉的段落。

MCP 暴露 10 个工具，覆盖从投递到验收的完整链路：

| 工具 | 用途 |
|---|---|
| `transcribe_start` | 提交后返回 `job_id`，同路径、指纹和配置复用任务 |
| `transcribe_status` | 查状态，`wait_seconds` 可做有界长轮询（上限 25 秒，见下） |
| `transcribe_result` | 分页取逐段结果，返回 `has_more` 与「未拉完不得总结」硬提示 |
| `transcribe_cancel` / `transcribe_list` | 取消任务、列出最近任务 |
| `search_meetings` / `index_meetings` | 跨会议 FTS5 检索与建索引 |
| `render_timeline` | 说话人泳道图 HTML |
| `export_minutes` | 纪要结构化导出成 JSON（待办、决策、各节） |
| `eval_minutes` | 纪要质量门禁（编造数字、溯源率、必填节、出处覆盖） |

三个设计要点：

- **参数自描述**。`transcribe_start` 的 `options` 是 Pydantic 模型，25 个字段的类型与合法枚举值全部进 `inputSchema`，`additionalProperties: false`。其中 `reconcile_overlap` 默认关闭。拼错参数在 schema 校验阶段就会失败。
- **结构化输出**。每个工具声明 `outputSchema` 并返回结构化结果，字段名是稳定契约。工具还带 `readOnlyHint`/`destructiveHint`/`idempotentHint` 注解，将来要做只读模式可直接按注解过滤注册。
- **大结果不塞上下文**。成稿挂在 `meeting://{stem}/transcript`、`/minutes`、`/timeline` 三个资源模板上，agent 按需读取；逐段内容用分页，不会把上万字稿件一次压进对话。

`transcribe_start` 把状态写入 `~/.av2m/jobs/`（`AV2M_JOBS` 可覆盖）。多个本机 MCP 服务共用该目录时，`filelock` 保证一次只执行一条管线，每个服务最多排队 100 个任务。单任务默认最多运行 24 小时，可通过 `AV2M_JOB_TIMEOUT` 设置秒数。独立 CLI 不参与这条队列。

提交时结合源绝对路径、文件元数据、首尾各 1 MiB、参数、默认词表和引擎配置判断复用。主管线仍按完整源文件哈希隔离工作目录。已完成任务复用前还检查结果快照和成稿哈希。排队期间更换素材会使任务失败，请重新提交。

独立监控进程接手后，即使提交进程退出，只要监控进程仍在运行，新会话就能按原编号查询或取消。部分宿主（如 Windows 上的 MCP SDK 2.3）关闭会话时会结束整个进程树。此时或任务还在内存队列中就断开时，状态查询会返回 `failed` 和 `interrupted=true`。确认原管线已停止后，用相同路径和配置再次提交。身份未变时沿用原编号，并复用仍有效的缓存。不会自动重新执行磁盘中的历史命令。

新快照超过 128 段时会生成 `pages.json`，记录每块的字节位置、校验值和说话人等元数据。分页只解析涉及的块。旧快照或分页索引损坏时回退到整份快照，所读正文校验失败时拒绝提供该页。SQLite 同步记录每份文件的全文索引行号范围，更新时用会议编号和区间双重校验，旧库会在下一次更新相关文件时补齐。

等 `transcribe_status` 返回 `completed` 后，用 `transcribe_result` 分页读取本次改名、纠错后的结果。仅有全文的单人转写返回一段，起止时间为 0 表示没有时间戳。旧任务有多个候选缓存时需重新提交。资源名重复时用 `meeting://{job_id}/transcript` 精确读取。取消排队任务会阻止启动，运行中任务由原工作进程终止，返回 `running` 时应继续轮询。

CLI 可用 `--json --include-transcript` 获取同一份结构化结果。此选项仅允许单文件转写，全文只进入标准输出的 `transcript` 字段，默认关闭，共享的 `manifest.json` 不含该字段。

长轮询上限取 25 秒而不是常见的 60：MCP 客户端的工具调用超时普遍在 30 秒档（2026-11-26 在 ZCode 实测，设 60 秒时 30 秒即被掐断并报 timeout，等待全白费）。需要更久的等待就多次调用，每次都在客户端超时线以内。

### 接入 MCP 客户端

以 ZCode 为例，在 `~/.zcode/cli/config.json` 的 `mcp.servers` 下加一项即可，下次会话自动加载：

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

已在 ZCode 真实走查十个工具全部可调，覆盖「提交转写 → 轮询 → 分页取结果 → 纪要导出 → 质量门禁 → 索引检索 → 泳道图 → 资源读取」完整链路。SDK 1.x（`FastMCP`）与 2.x（`MCPServer`）都支持，CI 双版本各跑一遍。

CLI 侧加 `--json`：stdout 只出一个可被 `jq .` 解析的 JSON 对象（进度与日志走 stderr），退出码固定为 `0` 成功 / `1` 有素材失败 / `2` 参数错误 / `20` 输入不存在 / `30` 参数冲突，错误体含 `code` 与 `suggestion`。不带 `--json` 时人类可读输出与旧版完全一致。

命令行和 MCP 的纪要校验共用纪要技能的原文读取器，`--source` 可给 Word 或 Markdown。读取失败或正文为空会报错。`minutes_eval.py --gate` 会剔除小时级时间戳和时间范围，核对数字、相邻单位、常见指标和会议内容里的明确分工。没有可核对项时，报告显示“未评估”，JSON 对应值为 `null`。历史行动项表仍可校验，新会议稿无需添加待办表或在交付稿中写出处。模糊指代、同义改写和语义判断仍需人工复核。

## 项目结构

```
Av-To-Transcript-And-Minutes/
├── av_to_transcript_and_minutes.py   主脚本，①→⑤ 全流程编排
├── benchmark_quality.py              质量基准：DER / CER / cpWER
├── test_pipeline_e2e.py              端到端回归（合成素材）
├── hotwords.example.txt              热词表模板
├── replace_dict.example.txt          纠错词典模板
├── pyproject.toml / uv.lock          依赖真相源与锁定版本
├── requirements.txt                  兼容入口
├── docs/
│   ├── project-info.md               架构、模块表、本机环境与显存边界
│   ├── landscape-2026-11*.md         五轮同类项目与模型格局调研
│   ├── optimization-roadmap-2026-11.md
│   ├── impl-plan-2026-11-r4.md
│   └── design-specs/                 设计规格档
├── scripts/
│   ├── make_fixtures.py              合成带标注的回归素材
│   ├── oss_upload_bridge.py          filetrans 的公网 URL 桥接
│   └── check_skill_sync.py           独立技能与用户级安装的同步比对
├── tools/
│   ├── speaker_timeline.py
│   ├── meeting_index.py
│   ├── minutes_quality.py
│   ├── minutes_eval.py
│   └── mcp_server.py
├── tests/
│   ├── test_quality_baseline.py
│   ├── test_tools_units.py           工具层纯逻辑 + MCP 契约面（137 项）
│   └── test_mcp_e2e.py               MCP stdio 真实握手与工具调用（21 项）
├── skills/
│   └── funasr-transcribe/            转写技能与引擎
│       ├── SKILL.md
│       ├── references/advanced.md
│       └── scripts/
│           ├── qwen_asr.py           识别、分离、字幕、纠错
│           ├── transcribe.py         FunASR 原生通道备选
│           ├── itn_zh.py             中文逆文本正则化
│           ├── firered_mem_patch.py  AED 显存补丁
│           ├── diarize.py
│           └── test_*.py
└── .github/workflows/tests.yml
```

纪要技能不在本仓，见下节。

## 纪要与 Word 文档技能（独立项目）

纪要的模板、校验器与排版脚本在独立仓库 [ADC1920/meeting-notes-expert](https://github.com/ADC1920/meeting-notes-expert)，本仓不携带副本。统一入口 `meeting-notes-expert` 可整理总结、生成 Word，也可对现有文档做修订、批注和预览。基础 Word 出稿随转写项目提供。

```bash
git clone https://github.com/ADC1920/meeting-notes-expert.git ~/.zcode/skills/meeting-notes-expert
python "$HOME/.zcode/skills/meeting-notes-expert/scripts/validate_minutes.py" --selftest
```

本仓的 `tools/minutes_quality.py` 与 `tools/meeting_index.py` 按
`MEETING_SKILL_DIR` → `~/.zcode/skills` → `~/.agents/skills` → `~/.claude/skills` → `~/.codex/skills`
顺序自动找技能。缺失时会提示并跳过导出或索引，不影响转写。

开发时将独立仓库放在本项目同级。运行 `python scripts/check_skill_sync.py` 可检查文件和版本，`--user-root` 可明确指定安装根目录，例如 `~/.codex/skills`。如需同步，先核对本机差异并保留需要的修改，再运行 `python scripts/check_skill_sync.py --fix`。

## 验证与质量基线

```bash
# 端到端回归（自动合成 TTS 素材，断言全链路产物）
python test_pipeline_e2e.py

# 质量基线（DER / CER / 重叠检测，素材缺失自动生成）
python tests/test_quality_baseline.py

# 引擎与工具单测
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
python tests/test_tools_units.py
python tests/test_meeting_regressions.py -v
python tests/test_backend.py
python tests/test_workflow.py
python scripts/benchmark_backend.py  # 合成 2 万段分页和 10 万条背景数据的索引更新，需 mcp
python tools/minutes_eval.py --selftest

# MCP 服务契约（需 mcp SDK；未装时整体 SKIP）
python tests/test_mcp_e2e.py

# 基准自检与技能同步自检
python benchmark_quality.py --selftest
python scripts/check_skill_sync.py --selftest
```

CI 的 `offline` 组在 Python 3.10 和 3.12 上安装 NumPy、SciPy，检查语法并用合成文本验证评分、抢话校对与生成逻辑。`skill-minutes` 组验证 Word 交付与纪要工具，`engine-units` 组验证识别引擎的纯函数，`mcp-e2e` 组通过 stdio 验证 MCP 1.x 和 2.x。`quality-baseline` 组只验证入口与环境自检。需要模型和显卡的质量门槛在本机执行。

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
# 本地 CUDA 回归。缺少素材时严格模式会失败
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

抢话对照共用一次识别的前后两版文本，检查跨说话人的重复单元数与 cpWER。短插话召回率按与另一人重叠、时长不超过 2.5 秒且不超过 8 个单元的参考发言统计，要求在相交时段找回对应说话人的文字。没有此类标注时不计分。

当前基线（合成双人素材）：DER 9.86%、CER 0、重叠检测 1 处 5.4 秒。质量门槛：DER ≤ 0.25、CER ≤ 0.30。

### 性能参考

#### Qwen CUDA 与 pyannote

在 CUDA 会议模式下，首次加载 Qwen 的时间推迟到 pyannote 分离完成后。已驻留的批处理模型继续复用。对 community-1 的 WeSpeaker ResNet34，同一批内相邻且逐样本相等的波形共用帧特征。池化仍逐个应用原说话人掩码，保留重叠检测和跨块映射。不支持分步提取的模型沿用原始调用。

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

#### 复跑带标注的长会议

准备 `.tmp/fixtures/dialog.wav` 和对应的 `.wav.ref.json` 后，在具备本地模型、CUDA 和 nvidia-smi 的环境执行。每次使用新目录，`--root` 可指定另一版本的代码目录。

```bash
python scripts/benchmark_asr.py .tmp/bench-before --root <旧版本目录>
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

RTX 5070 Ti 16GB，28 分钟中文会议（此前版本）：

| 环节 | 耗时 |
| --- | --- |
| 人声分离（Demucs） | 约 1 分钟 |
| 说话人分离（pyannote） | 约 40 秒 |
| 识别（Qwen3-ASR） | 约 87 秒 |
| 全流程 | 约 4 分钟 |

8GB 显存的边界（RTX 4060 实测）：识别、分离、字幕、RTTM、ITN、声纹库全部可用。不开情绪时完整管线峰值 4.9 至 6.2GB，安全。唯一硬边界是 `--emotion`，emotion2vec 整段推理显存随时长线性上涨，开情绪后峰值升到 7.7GB 只余 0.28GB，10 分钟音频单独跑就 OOM，安全区间约 5 分钟以内。超限时打 warn 跳过情绪标注，转写不受影响。

## 设计要点

**噪声门是必需环节。** Demucs 在静音段输出低电平伪影，会让下游 VAD 把整段连成一块，说话人分离随之报废。链路在分离与转写之间插入 `agate` 噪声门恢复段间真静音。

**切点吸附静音。** 超长段切分不做等分，在每个理想切点前后 50ms 窗内找最低能量位置，把切点移到声门闭合处。等分点常落在词中间，接缝处会出现残字或重复。

**跨块说话人映射用声纹，不用时间投票。** 同一人跨块会各自得到独立标签，不映射就会凭空多出说话人。声纹按段独立判定，与块边界位置无关；时间重合投票只作声纹不可用时的兜底，块边界正好切在换人处时会投错边。

**分块下限 30 秒。** 实测 10 秒块内 pyannote 会把两人合并成单标签，强制人数约束也救不回来。

**VAD 按用途选，不盲目上新模型。** `--vad auto` 在分离链路用 fsmn，在 `--no-diarize` 长音频分段用 FireRedVAD。依据是实测：同一段 25 秒双人素材，fsmn 切 4 段得 4.53% DER，FireRedVAD 切 9 段得 7.23% DER，碎段让声纹聚类变差；但 FireRedVAD 作为纯分段边界快约 20 倍（8.5s 降到 0.37s），所以只在不需要分离的链路启用。

**AED 显存三层防护。** 分块注意力（softmax 按行独立，数学等价）加时长感知分批，加 OOM 拆批与静音点二分兜底，再配 bf16 与 decoder mask 缓存。实测 4×107s 批量峰值显存 11.8GB 降到 3.5GB，推理提速 3 倍。不改官方源码，monkey-patch 可还原。

**批级断点续跑只认分段边界。** partial 文件的计划键是 VAD 与聚类产出的分段边界序列，这两步是确定性的；识别参数一变，旧 partial 自然失效，不会被误用。

**torchcodec 绕行。** pyannote 会带入 torchcodec，它与静态 FFmpeg 不兼容。链路用 soundfile 预载波形、把 numpy 波形直接传给 processor，绕开解码路径。仍遇报错可 `pip uninstall torchcodec`，管线不依赖它。

**工具面按「agent 能自己用对」设计，不按「参数齐全」设计。** 转写选项是有类型的模型而非自由 dict，枚举值收进 schema，互斥组合在提交时拒绝——这三条都是为了把错误提前到调用那一刻，而不是让 agent 轮询到 failed 再翻日志。代价是每加一个参数要同时改模型与命令行映射表（有导入期断言兜着）。

## 已知限制

- 抢话极严重的会议仍可能过切（实测 35 簇收敛到 2 簇，但不保证 100%）；重叠区间只做标记，不拆分同一时段的双人文本
- 说话人编号在不同次运行间可能互换，用 `--names` 固定映射，`--speaker-db` 跨文件复用身份
- 非中文素材的字幕时间戳会偏，`native` 对齐器要等上游支持 Qwen3-ForcedAligner 的权重结构
- FireRedASR2-AED 是可选引擎，需另下模型与代码
- WeTextProcessing 依赖 pynini，Windows 下需 MSVC 编译，装不上时 ITN 用自写规则
- Word 由 `tools/word_layout.py` 使用项目依赖 `python-docx` 本地生成，排版失败会报告错误。
- 质量基准需要人工标注素材，没有基线时优化效果只能靠主观判断
- `--clean` 会删缓存与中间 wav，之后换参数重转要重新走分离
