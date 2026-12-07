# 项目规则 · Av-To-Transcript-And-Minutes

通用规则见全局 `~/.zcode/AGENTS.md`。

## 核心资产

| 资产 | 位置 | 说明 |
|---|---|---|
| 主管线脚本 | `av_to_transcript_and_minutes.py` | 音视频 → 转写文稿 / 会议纪要，一条命令全流程 |
| 质量基准 | `benchmark_quality.py` | 转写质量对比（DER / CER / 重叠检测），已入库，支持 `--selftest` |
| 识别技能 | `skills/funasr-transcribe/` | 识别引擎技能，随本仓分发 |
| 纪要技能 | **独立仓库** `github.com/ADC1920/meeting-notes-expert` | 模板、校验器、排版脚本。**本仓不携带副本**，需单独安装到 `~/.zcode/skills/`；本仓代码按环境变量与用户级目录自动定位，找不到则降级 |
| 端到端测试 | `test_pipeline_e2e.py` | 管线冒烟 |
| 项目档案 | `docs/project-info.md` | 架构、模块表、依赖与环境分层 |

## 操作流程

1. 改代码前先看 `git status`：本机存在未提交的业务改进，勿盲目 reset。
2. 本地运行：`python av_to_transcript_and_minutes.py --help`；系统依赖 FFmpeg 需在 PATH。
3. 真实词表（`hotwords.txt` / `replace_dict.txt`）含业务信息，永不入库，用 `*.example.txt` 模板。
4. 改动影响识别参数后，跑 `python tests/test_quality_baseline.py` 对照门槛（DER ≤ 0.25、CER ≤ 0.30）。
5. 提交前跑 CI 等价检查：`python -m py_compile` 全脚本，再依次跑 `skills/funasr-transcribe/scripts/` 下各 `test_*.py` 与 `tests/test_tools_units.py`。
6. 依赖用 uv 管理：`uv sync` 按 `uv.lock` 安装（torch 走 cu130 索引）；改依赖改 `pyproject.toml` 后重跑 `uv lock`，不要手改 `uv.lock`。判断装对没有看版本后缀有没有 `+cu130`，只看版本号会漏掉 CPU 版。
7. **纪要技能是独立项目**（`github.com/ADC1920/meeting-notes-expert`），本仓不再携带副本。改动该技能请到独立仓库进行；本仓只保留 `scripts/check_skill_sync.py`，用于比对「独立仓库 / 用户级安装」两处是否一致（`--fix` 把独立仓库版覆盖到用户级）。历史上出过用户级长期停在 v1.8.1 未被发现的事故。
8. 项目代码**不硬依赖技能路径**：`tools/minutes_quality.py` 与 `tools/meeting_index.py` 按「`MEETING_SKILL_DIR` → `~/.zcode/skills` → `~/.agents/skills` → `~/.claude/skills` → 本仓副本」定位，技能未安装时降级而非崩溃。改这类定位逻辑时保持同样顺序，别把仓库副本放回首位。

## 工具层（tools/）

| 工具 | 跑法 | 说明 |
|---|---|---|
| `speaker_timeline.py` | `python tools/speaker_timeline.py <json\\|docx> -o 时间轴.html` | 说话人泳道图；输出是 HTML 片段，喂给支持内联渲染的宿主 |
| `meeting_index.py` | `python tools/meeting_index.py add <目录>` / `search <词>` | 跨会议检索；中文走 trigram，两字词退 LIKE |
| `mcp_server.py` | `python tools/mcp_server.py` | MCP 工具服务（stdio），需 `uv sync --extra mcp` |
| `validate_minutes.py` | 加 `--export <json>` | 纪要导出结构化 JSON（待办表、决策列表） |
| `minutes_quality.py` | `python tools/minutes_quality.py <纪要> --source <原文>` | 纪要导出 + 校验的统一入口；出稿时同目录有纪要会自动触发 |
| `minutes_eval.py` | `python tools/minutes_eval.py <纪要> --source <原文> [--gate]` | 质量评测门禁（编造数字/溯源率/节齐全度）；语义类指标只列不判 |

调用约定：MCP 的 `transcribe_start` 立即返回 `job_id`，不要在同一次调用里等转写完成；查询用 `transcribe_status` 轮询。参数只接受白名单，拼错的键会被拒而不是静默忽略。

## 产物与缓存约定

- 主产物：`{名}.md`（稿件）、`{名}.docx`（排版稿）；可选 `.srt` / `.vtt` 字幕、`.rttm` 说话人日志。
- 附属产物独立判定：缺 `.vtt` 或 `.rttm` 时走「补文件」通道，复用缓存转写，不重跑分离与识别。
- 缓存键不含纯字幕参数（`--align-engine` / `--max-line` / `--min-dur` / `--max-cps`），也不含 `--vad fsmn`（与升级前默认等价），改这些不会触发全量重转。
- `--names` 同样不进缓存键（2026-11-18 起）：改名只覆盖显示名，命中缓存后按 `spk` 重算 `spk_name`，不重跑识别。改回计入键会让改名重新变成全量重转。

## 成稿命名（2026-12-07 用户裁决）

- **原文与纪要都按「<类型>-<主题>-<日期>」命名**：`原文-白胚检测与库存数据闭环-20261207.docx`、`纪要-白胚检测与库存数据闭环-20261207.docx`。不再用「会议原文-<录音名>」这种只有录音设备名的写法。
- 管线侧加 `--topic "主题"` 即按此命名，日期取录音文件名里的 8 位录制日；不给 `--topic` 仍走旧命名（向后兼容既有目录与缓存）。
- 纪要文件名由会话内 AI 手工落盘，必须与原文用**同一个主题和日期**，靠 `tools/minutes_sidecar.py` 的 `find_minutes()` 按主题前缀发现并做校验/去重/清洗。
- 主题里的路径分隔符由管线替换成下划线，避免产物落到别的目录。
- 判据在代码里：`output_stem()`（主管线）与 `test_output_naming()`（216 项单测之一），改命名规则两边一起改。

## 交付稿清洗（出处与逐字原话）

- **交付的纪要 docx 不带出处标注，也不带整句口语原话**。出处（`（出处：1:09:10「…」）`、备注里的 `出处：00:35 说话人1；`）与 ≥20 字的「…」逐字引文都属「校验需要、交付不要」。
- 已挂进管线收尾：`handle_minutes_sidecars` 跑完校验后自动调 `tools/strip_minutes_sources.py`，就地清洗同目录的 `会议纪要-*.docx`，日志出现 `[纪要清洗]` 行。不需要每次手工跑。
- 出处自动删；长引文**只报不改**——改写口语原话属语义判断，脚本硬改会歪曲原意，必须由写稿人看着原文重述。检出后非零退出，管线日志提示「仍需人工处理」。
- md 稿不动：工作子目录的 `会议纪要-*.md` 是校验器输入，剥了出处会让数字与责任归属溯源全部失效。
- 判据钉在代码里，不靠记忆：`tools/strip_minutes_sources.py --selftest`（20 条断言）与 `tests/test_tools_units.py` 的 `test_strip_minutes_sources` / `test_clean_delivered_minutes` 覆盖。

## 纪要文体：一事一说（2026-12-05）

用户对纪要约稿的要求是**「参与人能条理记住会上说了什么，简单明了，不重复」**。技能模板本身不会自动去重——同一件事在「会议结论」「关键决策」「会议内容」三节各写一遍是最常见的返工原因。实测 111 分钟素材的首版 4300 字，去重后 1943 字、5 页降 4 页。

**各节职责边界，一个事实只归一处**：

| 节 | 只答什么 | 禁止 |
|---|---|---|
| 会议结论 | 最终定了哪几件事 + 前提，两到三句 | 复述决策正文 |
| 关键决策 | 定了什么，肯定句式，一条一事 | 展开依据、背景、状态、备选方案 |
| 会议内容 | 为什么这么定、口径与数字怎么来的、示例 | 复述已写进决策的结论 |
| 待定与开放问题 | 真未决的、卡在哪 | 重复待办里已有的任务 |
| 风险与顾虑 | 真风险与顾虑 | 把已定的兜底安排写成风险 |

**判据**：拆开决策节与内容节，同一句话不应在两处出现。任务索引（待办写「设计 20% 扣减名目」、待定写「名目尚未形成」）不算重复，因为各管一件事。

**成稿目标**：正文（不含基本信息与待办表）约 2000 字量级；页数控制在 4 页内。超过说明有重复没剔净，先回去查跨节重复，不要靠删信息压长度。

**机检**：`tools/check_minutes_dup.py`（管线收尾已自动调用，日志出 `[纪要去重]`）。判据是句子级 trigram containment——「决策句被内容句包含」接近 1.0 才报，换了主谓的同义改写约 0.4 不报。删哪一处仍由人判：保留更靠前的一节。

## 识别引擎

- 默认识别引擎可用环境变量 `ASR_ENGINE` 覆盖本机默认值（如 `ASR_ENGINE=cloud`），命令行显式传参优先。- `--diarize-engine auto` 在会议模式下先探测 pyannote.audio，未装时回落 campp 并提示，不再子进程崩溃。
- 未装 demucs 时分离环节直接报可读结论并按单素材计失败，批量不中断；纯人声素材加 `--no-separate` 绕开。
- `article-format` 定位顺序：`ARTICLE_SKILL_DIR` → `~/.zcode/skills` → `~/.agents/skills` → `~/.claude/skills` → 仓库 `skills/`。

## 本机专属目录（已 gitignore）

- `archive/` 旧版本归档，`samples/` 纪要样例，`out/` video2code 产物，`.v2c/` 插件工作区，`.tmp/` 中间产物。
- `memory/agent-log.md` 与含本机盘符路径的接续记录只留本机，不入库。
- 用户主目录下另有两处本机数据，在项目外故 gitignore 不覆盖，也都不入库：
  - `~/.av2m/meetings.db` 跨会议检索索引（`tools/meeting_index.py`，可用 `AV2M_INDEX` 覆盖）
  - `~/.av2m/jobs/` MCP 任务状态（`tools/mcp_server.py`，可用 `AV2M_JOBS` 覆盖）
  两者都含真实会议路径与逐段原文，换机需自行迁移，删掉只影响检索与任务查询、不影响成稿。

## 后端健壮性约定（2026-12-05）

- **子进程读应答必须带超时**。`AsrWorker` 的 `readline()` 曾无超时：worker 卡死（模型 hang、CUDA 设备丢失）时 `poll()` 仍返回 None，整批任务无声挂住。现按素材时长自适应超时（`TIMEOUT_PER_AUDIO_SEC = 3.0`，下限 120 秒），超时即 kill 并回退逐文件。
- **OOM 必须自动降级**。Qwen 分支的置信度计算会为每步保留完整词汇分布，长素材必炸。`qwen_transcribe_oom_safe` 捕获后拆半重试（深度 3），单块仍失败时抛可读建议。AED 分支用「空结果」作 OOM 信号，Qwen 用异常——两条路径信号不同，别混用。
- **可重建的中间产物要有淘汰机制**。缓存与分离音频用 `tools/prune_cache.py`（`--cache-max-age` / `--cache-max-size` / `--prune-cache`）；MCP 任务目录在每次 `transcribe_start` 前按数量清理（`AV2M_JOBS_KEEP` 默认 50，`run.log` 超 2 MB 只留尾部）。**成稿与用户素材永不删**，可删清单是文件名白名单。
- **探测类失败要留痕迹**。音量、信噪比、pyannote 可用性这类可选增强，失败返回 None/False 是对的，但要过 `_degraded()` 记一条带异常类型名的日志（同一能力+类型只报一次）。静默吞掉异常会让「缺库」表现成「没这个能力」——CI 上那个 docx 用例崩整个文件就是同一类问题。

## 文档

- 用法与参数：`README.md`
- 项目档案与流水：`memory/agent-log.md`
