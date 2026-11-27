# PaperTrail 数据处理 / 蒸馏采集

目标：用多样虚拟人与小埋对话，蒸馏 DeepSeek（当前配置为 `deepseek-v4-flash`）在 AgentScope 上的行为，为后续 Agent SFT 准备清晰对话链路。

## 虚拟人

代码：[`dataset/paper_trail_data/personas.py`](../../dataset/paper_trail_data/personas.py)

- 8 类角色：在读硕士、博士生、青年教师、算法工程师、写综述、跨方向转行、独立研究者、组会质疑者
- 采样时带主话题、岔开话题、口吻和 `jump_plan`（含身份/人物追问）
- **1 轮 = 用户一句 + 小埋一整轮回复**；单条对话最多 **20** 轮
- 虚拟人提示刻意压「需求说明书」口吻：目标只作内心动机，开口要短、含糊，让小埋追问后再慢慢补
- 虚拟人按会话保存双方完整对话，每轮以 JSON 聊天记录传入此前自己的发言和小埋的全部回复，不截断；明确标注 user 为虚拟人、assistant 为小埋。轮次引导和改写请求不作为真实聊天历史，历史只记录最终发出的虚拟人短句；短句要求仅约束虚拟人的输出。
- 每次采样写入 `prompt_version`（当前 `v6-human-shortchat-5`），便于按版本回溯构造数据

只看采样、不花额度：

```bash
python interface/run_paper_trail_collect.py --dry-sample --count 8 --seed 7
```

## 落盘内容（两边都记）

每次会话目录：

- 人工网页对话：`data/paper_trail/web/<session_id>/`
- **虚拟人构造**：`data/paper_trail/constructed/constructed__<persona_id>__<session_id>/`

一眼能看出是构造数据。目录内文件：

| 文件 | 内容 |
| --- | --- |
| `trajectory.json` | AgentScope **message** 侧：user / assistant / tool，含 thinking |
| `llm_calls.json` | **LLM** 侧：每次真正发给 DeepSeek 的 messages、tools，以及解析后的回复 |
| `dialogue_chain.json` | 按轮对齐的链路：每轮含 user、assistant 正文、该轮 agent_messages、该轮 llm_calls |
| `conversation.json` | 界面用摘要 |
| `persona.json` | 虚拟人设定（采集时） |
| `virtual_user_calls.json` | 虚拟人自己的 flash 调用（采集时） |
| `manifest.json` | 配置、用量、persona、moves |

## 采集

默认很省：1 条对话、每条 4 轮（`--max-turns` 是每场固定跑满的轮数，不是上限），模型读 `configs/paper_trail/agent.toml`（flash）。批量采集默认并行度 `2`，建议手动控制在 `2–3`。

```bash
# 先 dry-sample 确认角色
python interface/run_paper_trail_collect.py --dry-sample --count 1 --max-turns 3

# 真正调用模型（会消耗额度；终端有会话/轮次进度条）
python interface/run_paper_trail_collect.py --count 1 --max-turns 3 --seed 7

# 大批量示例
python interface/run_paper_trail_collect.py --count 10 --max-turns 20 --seed 7

# 更快一点：并行 3 条
python interface/run_paper_trail_collect.py --count 10 --max-turns 20 --seed 7 --concurrency 3

# 持续构造到额度不够自动停
python interface/run_paper_trail_collect.py --count 8 --max-turns 12 --seed 101 --concurrency 3 --loop
```

实现：[`agent/paper_trail/collect.py`](../../agent/paper_trail/collect.py)。采集时会打印总会话进度、总轮次进度，以及每条完成后的目录路径；需要完整 JSON 时加 `--json`。网页人工对话同样会写 `llm_calls.json` 与 `dialogue_chain.json`。

### 失败处理与断点续跑

两种后端通用：

- **按 seed 续跑（默认开启）：** 同一个 seed 抽到的人设完全相同。某个人设在存储目录下已有完整会话（计划的每一轮都完成）就跳过，只补缺失或失败的会话。`--no-resume` 关闭，强制重新采集。
- **`--batches N`：** 连续跑 seed、seed+1 … seed+N-1。中途断了（Ctrl-C、断网、休眠、额度用完），原样重跑同一条命令即可，已完成的会话不会重复采集。
- **单场失败不拖垮整批：** 换一个新会话重试 `--retries` 次（默认 1），仍失败就记为失败，其他会话继续。额度不足或未登录会立即停止全部，正在跑的会话标为中断；连续 3 次会话失败也会停止（多半是系统性问题）。
- **退出码：** `0` 全部完成；`3` 有会话没补齐（重跑同一命令只补这些）；`2` 额度不足；`1` 未登录或连续失败；`130` 手动中断。

每场 `manifest.json` 的 `collect_status` 记录 `state`（`running` / `complete` / `failed` / `interrupted`）、`turns_done` / `turns_planned` 和 `error`；`batch` 记录 seed、槽位序号和第几次尝试。被补跑取代的残缺会话保留在原处，另记 `collect_status.superseded_by`，其中已完成轮次的调用仍可转 SFT。批次汇总 `batch-<seed>-<版本>.json` 每个槽位记 `status`、`attempts`（每次失败的目录和原因）和 `previous`（之前的残缺会话）。早于 `collect_status` 的会话按"状态为 completed 且轮数等于计划轮数"判断是否完整。

### CodeBuddy CLI 后端（不走 DeepSeek API）

`--backend codebuddy` 让小埋和虚拟用户都改走 CodeBuddy Code CLI 的无头模式，费用记在 `codebuddy` 登录的账号上，不需要 `DEEPSEEK_API_KEY`。不加 `--backend` 时仍是原来的 DeepSeek 方式，命令和产物都不变。

准备：`npm install -g @tencent-ai/codebuddy-code`，在终端运行一次 `codebuddy` 完成登录。配置见 [agent_codebuddy.toml](../../configs/paper_trail/agent_codebuddy.toml)：教师 `deepseek-v4.1-flash` + `reasoning_effort = "high"`，虚拟用户同模型、低思考。模型和思考程度每次调用都显式传入，不受 CLI 全局设置影响。

```bash
# 先跑 1 场小样，确认效果和积分
python interface/run_paper_trail_collect.py --backend codebuddy --count 1 --max-turns 3 --seed 7
# 已有 agent 环境时也可以直接：
agent/.venv/bin/python -m paper_trail.collect --backend codebuddy --count 1 --max-turns 3 --seed 7

# 批量：seed 104–108 共 5 批，每批 8 类角色各 1 场、每场 12 轮；中断后重跑同一命令续跑
# caffeinate -i 防止 Mac 休眠（系统自带）
caffeinate -i agent/.venv/bin/python -m paper_trail.collect --backend codebuddy \
  --count 8 --max-turns 12 --seed 104 --batches 5 --concurrency 2
```

工作方式：每轮用户发言调用一次 `codebuddy -p --output-format json`，第 2 轮起加 `--resume` 续接同一会话；`--system-prompt-file` 换成小埋提示，`--tools ""` 关掉内置工具，只通过 MCP 加载 5 个论文工具。CLI 在系统临时目录里运行（仓库内会读到 `AGENTS.md`），会话结束后删除临时目录和 CLI 在 `~/.codebuddy/projects/` 下留下的记录。

CLI 的输出先写进临时文件，进程退出后再读取。不能用管道：macOS 上 Node 写管道是异步的，CLI 退出时会丢掉还没写进去的部分。`--resume` 每轮都会把整场历史重新输出一遍，后期单轮输出有几百 KB，曾在 64KB 处被截断。输出无法解析时报"CLI 输出不完整（N 字节）"，该轮按失败处理。

产物写入 `data/paper_trail/constructed_codebuddy/constructed__<persona>__<session_id>/`，与 DeepSeek 采集分开：

| 文件 | 内容 |
| --- | --- |
| `manifest.json` 等 | 与原采集同名同格式；manifest 另记 `backend`、`teacher_model`、`cli_version`、积分、`model_mismatch_steps` |
| `llm_calls.json` | 每次模型调用一条：小埋提示 + 此前历史 + 原工具 schema → 本步回复；工具名已去掉 `mcp__papers__` 前缀，工具结果已解包为原文；每条带 `status` 与 `exclude_reason` |
| `raw/teacher_calls.jsonl` | 每轮 CLI 原始输出，可用 `paper_trail.codebuddy.session.rebuild_from_raw` 重新转换（与实时采集走同一套检查） |
| `raw/virtual_user_calls.jsonl` | 虚拟用户每次 CLI 调用的原始输出 |
| `raw/mcp_tools.jsonl` | MCP 服务端记录的每次工具调用与返回 |

批次汇总与质量报告写入 `data/paper_trail/collections/codebuddy/`。

哪些内容不会成为训练目标：

- 失败的轮次（超时、未登录、积分不足、CLI 报错）只记用户发言，不记 CLI 的报错回复；
- CLI 没返回会话 ID，或续聊时返回了另一个会话 ID（模型看不到前文），该轮按失败处理；
- 不是配置教师模型的步骤标 `exclude_reason=model_mismatch`；某个工具结果缺失后，之后上下文里都带着占位文本，这些步骤标 `missing_tool_result_in_context`。`to_sft.py` 默认跳过它们。

转 SFT 时指定输入输出目录，不覆盖 DeepSeek 数据集；`--max-tokens` 与训练的 `max_length` 一致（规则见下文"批量采集日志转换"）：

```bash
cd training/paper_trail && uv run python ../../dataset/paper_trail_data/to_sft.py \
  --input ../../data/paper_trail/constructed_codebuddy \
  --output ../../data/paper_trail/datasets/sft_codebuddy_16k/train.jsonl \
  --max-tokens 16384 --model ../../model/Qwen/Qwen3.5-4B
```

被补采会话取代的残缺会话（manifest 的 `collect_status.superseded_by` 不为空）默认跳过，记在输出 manifest 的 `skipped_sessions`；`--include-superseded` 可保留。

与 DeepSeek 后端的差异：虚拟用户无法设置 `max_tokens` 和温度，长度靠原有的改写规则和硬截断控制；改写时把初稿和改写要求合成一条提示。教师实际收到的工具结果外面多一层 MCP 内容数组的 JSON 包装，样本里还原为原文。

## 检查

```bash
interface/.venv/bin/python dataset/paper_trail_data/check_personas.py
interface/.venv/bin/python -m unittest paper_trail.checks.check_runtime
interface/.venv/bin/python dataset/paper_trail_data/quality.py
# CodeBuddy 后端（模拟 CLI 输出，不调模型）
agent/.venv/bin/python -m unittest paper_trail.checks.check_mcp_server paper_trail.checks.check_codebuddy
```

`quality.py` 会按 `prompt_version` 汇总开口长度、过长轮、复合句和背景泄露，结果写到 `data/paper_trail/collections/quality_report.json`。

## 转 SFT

### simple 日志转换教学示例

- [x] [code002_to_sft.py](../../agent/paper_trail/simple/code002_to_sft.py)：一个入口完成原始 model logs → SFT 清洗 → **全部会话、全部调用**的 loss mask 检查；原 code003 已合并移除。

从仓库根目录运行，复用训练环境中的 Transformers / PyTorch，仅加载本地 tokenizer，不加载模型或训练：

```bash
training/paper_trail/.venv/bin/python agent/paper_trail/simple/code002_to_sft.py
# 指定一个会话；输出目录必须尚不存在
training/paper_trail/.venv/bin/python agent/paper_trail/simple/code002_to_sft.py \
  --input data/paper_trail/simple/<session_id> \
  --output-dir data/paper_trail/mask_demo/my_demo
```

相对路径以仓库根目录解析，与执行目录无关。默认输入为 `data/paper_trail/simple/`，递归读取所有 `turn_*_call_*.json`，排除虚拟人调用、conversation 和 manifest。仅使用 `status=completed` 且请求和回复非空的调用；纯工具调用也有效。未完成或空调用计入跳过统计；损坏日志、缺失 schema 或 token 前缀不匹配均报出来源路径，不静默漏掉。所有样本通过转换及前缀检查后才写出新批次。

清洗规则：去掉目标和历史 assistant 的 reasoning；**任何有 tool_calls 的 assistant 都清空 content，只保留结构化调用和参数**。不带 tool_calls 的 assistant 保留回复正文。工具返回、工具 schema 和原始日志不改。每份日志转为一条样本，messages 为清洗后的历史加本次输出，tools 保留完整定义。

默认输出 `data/paper_trail/mask_demo/<时间_UUID>/`：

| 文件 / 目录 | 内容 |
| --- | --- |
| `README.md` / `index.json` | 全部会话和调用的索引，逐条链接检查结果 |
| `samples.jsonl` | 全量清洗后 SFT messages、tools、来源元信息 |
| `encoded.jsonl` | 与 samples 逐行对应的 input_ids、attention_mask、loss_mask、labels |
| `all_mask_segments.txt` | 所有样本的 mask 区段汇总 |
| `sessions/<session_id>/<日志名>/` | 每次调用的 sample.json、batch.json、tokens.tsv、rendered.txt、prompt.txt、mask_segments.txt、supervised.txt |
| `original_template.jinja` | 未经修改的模型原始模板 |
| `manifest.json` | 来源哈希、实际配置、代码版本、会话数、SFT 数、mask 数和跳过统计 |

`data/paper_trail/mask_demo/README.md` 指向当前全量批次。旧目录保留为历史记录，包含不同旧模板和单条示例，不再作为当前检查依据。原始日志保持不变，不覆盖旧批次。

每次调用只监督本次末尾输出；工具调用样本只监督调用本身，回复样本监督正文。训练接入时必须保留 `encoded.jsonl` 的 labels；直接把 `samples.jsonl` 交给监督所有 assistant 的 Trainer，会改变这里展示的 mask。token 前缀算法及空 think 边界见 [03_training.md](03_training.md#loss-mask-教学示例仅分词)。

产物尚未划分训练 / 测试集；训练前按会话或任务留出测试集，并检查目标模型长度。当前示例保留完整序列，不截断。

### 批量采集日志转换

把 `llm_calls.json` 转成 Qwen3.5 可用的 SFT 样本（含 tools schema；**默认去掉 teacher thinking**）：

```bash
# 在训练环境里运行，--model 用于精确计算长度；--max-tokens 与训练 max_length 一致
cd training/paper_trail && uv run python ../../dataset/paper_trail_data/to_sft.py \
  --max-tokens 16384 \
  --model ../../model/Qwen/Qwen3.5-4B

agent/.venv/bin/python dataset/paper_trail_data/check_to_sft.py
```

输出：`data/paper_trail/datasets/sft/train.jsonl` 和同名 `.manifest.json`。训练见 [03_training.md](03_training.md)。

**样本格式（默认 `--format prompt_completion`）：** 一次教师调用对应一行。`prompt` 是本次调用前的全部消息，`completion` 只有本次输出这一条，此外还有 `tools`、`chat_template_kwargs`（`enable_thinking=false`）、来源信息和 `fit`。TRL 只对 completion 计算 loss；历史里的 assistant 只作输入，它们在各自那次调用的样本里训练，每条输出只学一次。`--format messages` 输出旧格式，与 `assistant_only_loss=True` 搭配时会重复训练历史回复。

**清洗：** 去掉 reasoning；带 tool_calls 的 assistant（历史和本次输出都算）清空正文，只保留结构化调用，与 code002 一致，`--keep-tool-call-text` 可保留。

**长度：** 每条样本在转换时就放进 `--max-tokens`，训练时不再截断。传 `--model` 时按训练方式（带 tools、关闭思考）渲染后计数；不传则按 1.6 字符/token 估算，只适合本机粗看。超长时按顺序处理：

1. 当前轮不动：从最后一条用户消息到本次输出，以及系统提示和 tools；
2. 从最早的轮次开始"折叠"：旧轮只留用户消息和该轮最终回答，去掉中间的工具调用和工具返回，折叠到放得下为止；
3. 全部折叠仍超长，从最早的轮次开始整轮丢弃；
4. 当前轮本身超长，整条样本丢弃（`current_turn_over_budget`）。

有分词器时还会检查 prompt 是否为完整序列的 token 前缀（TRL 按这个前缀切分 completion，对不上只给警告），不一致的样本丢弃（`prefix_mismatch`）。

**manifest 统计：** `fit`（`unchanged` / `folded` / `dropped_turns` 各多少条）、`tokens`（p50 / p90 / max）、`dropped`（按原因）、`skipped_flagged`、`skipped_sessions`、`length_measured_by`。每条样本的 `fit` 记录本条折叠和丢弃的轮数以及最终 token 数。

采集时标记为未完成的调用默认跳过，不当训练目标：`status` 为 `running` / `failed` / `incomplete`（DeepSeek 流式中途断开时已记下半截回复），或带 `model_mismatch` / `exclude_reason`。跳过数量按原因写进输出 manifest 的 `skipped_flagged`；排查时可加 `--include-flagged` 全部保留。早于这些字段的旧记录没有标记，照常转换。`--input` / `--output` 的相对路径按执行目录解析。
