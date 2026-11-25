# PaperTrail Agent

小埋用 AgentScope 1.x 调用 DeepSeek（thinking 开启），通过只读 Hugging Face Papers 工具检索、阅读和比较论文。会话轨迹写入 `data/paper_trail/web/<session_id>/`，供界面回看和后续数据处理。该目录不提交 Git。

## 环境

在仓库根目录准备 Python 3.12+ 与 uv。密钥不要写入源码。

```bash
cp configs/paper_trail/.env.example configs/paper_trail/.env
# 填写 DEEPSEEK_API_KEY；可选 HF_TOKEN 以提高 Hugging Face 限额
uv sync --directory agent
```

配置见 [configs/paper_trail/agent.toml](../../configs/paper_trail/agent.toml)：当前教师模型为 `deepseek-v4-flash`。本地 SFT 推理改用 [agent_sft.toml](../../configs/paper_trail/agent_sft.toml)，通过环境变量 `PAPER_TRAIL_AGENT_CONFIG` 或 `python interface/run_paper_trail.py --sft` 切换。

## 代码

| 文件 | 职责 |
| --- | --- |
| [runtime.py](../../agent/paper_trail/runtime.py) | 会话、流式事件、DeepSeek thinking 对齐、轨迹与对话记录 |
| [tools.py](../../agent/paper_trail/tools.py) | 搜索、Daily Papers、元数据、分段阅读、关联资源 |
| [compact.py](../../agent/paper_trail/compact.py) | 工具返回给模型的精简字段；原始响应当场缓存 |
| [cache.py](../../agent/paper_trail/cache.py) | 成功 GET 的磁盘缓存与进程内同请求合并 |

工具只接受 Hugging Face / arXiv 的 HTTPS 链接或现代 arXiv ID。Daily Papers 是社区精选，不能当成全部最新论文。`read_paper` 按字符窗口返回 Markdown，长文用 `next_offset` 续读；返回内容可能只是介绍页。

## 产物

每个会话目录包含：

- `manifest.json`：会话 ID、标题、提交、配置、状态、用量；不含密钥
- `trajectory.json`：AgentScope 消息（含 thinking、工具调用与返回）
- `conversation.json`：界面用摘要（用户/助手正文、工具卡片、用量；不含 thinking）

成功的 Hugging Face 响应缓存在 `data/paper_trail/cache/`。`data/` 与模型权重不提交 Git。

每轮对话还会写入：

- `trajectory.json`：AgentScope message 轨迹
- `llm_calls.json`：发给 DeepSeek 的请求与解析后的回复；`status` 记录 `completed` / `failed` / `incomplete`，转 SFT 时跳过未完成的调用
- `dialogue_chain.json`：按「用户一句 + 小埋一轮」对齐的 SFT 友好链路

蒸馏采集见 [02_dataset.md](02_dataset.md)。

## 检查

```bash
interface/.venv/bin/python -m unittest paper_trail.checks.check_compact paper_trail.checks.check_runtime
```

覆盖缓存合并与 TTL、工具截断与 ID 校验、thinking 在多轮 assistant 消息中的对齐、流式工具循环，以及对话标题、conversation.json 与磁盘恢复。

界面启动与 API 见 [05_interface.md](05_interface.md)。

## 教学示例：逐次保存模型调用

- [x] [code001.py](../../agent/paper_trail/simple/code001.py) 接入 [RecordingModel](../../agent/paper_trail/simple/recording_model.py)，保留原有聊天与工具流程。

在仓库根目录运行（密钥配置同上）：

```bash
uv run --project agent agent/paper_trail/simple/code001.py
```

终端会显示记录目录，默认是 `data/paper_trail/simple/<随机会话ID>/`。`RecordingModel(directory=Path(...), **模型参数)` 可指定目录；相对路径按仓库根目录解析。每次模型调用保存 `turn_001_call_001_<唯一ID>.json`，中文直接显示并缩进。一句用户输入可能触发多次模型调用，它们的 `turn_index` 相同、`call_index` 递增。

`manifest_<唯一ID>.json` 记录代码提交与实际配置，尚未执行的数据处理、训练、评测留空。调用 JSON 包含模型标识、时间、请求消息与工具定义、回复正文、thinking、工具调用、token 用量、耗时和执行状态。工具返回出现在下一次模型请求的 `request.messages` 中。流式输出原样传递给 Agent；文件先记录 running，再在结束时保存最终累计结果，失败或中断也保留已获得的内容。此记录是模型调用视角，尚未再次发送给模型的工具结果不会包含在其中。真实密钥会脱敏，产物不提交 Git。

### VS Code 调试教学示例

- [x] [.vscode/launch.json](../../.vscode/launch.json) 提供 `PaperTrail: 调试 code001`。

用 VS Code 打开仓库根目录，安装 Python 与 Python Debugger 扩展。在“运行和调试”中选择该启动项，设置断点后按 F5；对话输入在集成终端进行。配置使用根目录 `.venv/bin/python`（对应根目录的 `uv run` 环境），工作目录固定为仓库根目录，并通过 `PYTHONPATH` 加入 `agent/`。环境变量可由 `configs/paper_trail/.env` 提供。`justMyCode: false` 允许进入 AgentScope 等依赖源码。

如果自动激活命令被误读为聊天输入，可使用附加调试，不更改普通终端设置。在已打开且环境激活完成的终端，从仓库根目录运行：

```bash
PYTHONPATH="$PWD/agent${PYTHONPATH:+:$PYTHONPATH}" uv run python -m debugpy --listen 127.0.0.1:5678 --wait-for-client agent/paper_trail/simple/code001.py
```

然后选择 `PaperTrail: 附加调试 code001` 并按 F5，程序会在连接后开始运行，对话仍在原终端输入。该方式需要 uv 环境中有 debugpy（当前根目录环境已安装），VS Code 不会创建新的调试终端。

### 教学示例：虚拟人与 code001 自动对话

- [x] [code001_fakeuser.py](../../agent/paper_trail/simple/code001_fakeuser.py) 复用现有 8 类、16 个角色模板和 `VirtualUser`，直接调用 `code001.PaperSession.chat()`，终端展示人设、逐轮发言及小埋的流式回复和工具调用。

在仓库根目录、使用上述 Agent 环境运行：

```bash
uv run --project agent agent/paper_trail/simple/code001_fakeuser.py --list
uv run --project agent agent/paper_trail/simple/code001_fakeuser.py --dry-run --seed 42
uv run --project agent agent/paper_trail/simple/code001_fakeuser.py --category industry_engineer --turns 3 --seed 42
```

默认随机角色、3 轮，最多 20 轮；`--seed` 固定人设采样，模型发言仍可能变化。`--list` 和 `--dry-run` 不需要密钥，也不请求模型。正式运行需要 `DEEPSEEK_API_KEY`；小埋读取 `configs/paper_trail/agent.toml`，虚拟人沿用 `VirtualUser` 的 `user_llm_settings()` 配置。每轮将双方此前的完整对话交给虚拟人生成下一句话。

输出在 `data/paper_trail/simple/<随机会话ID>/`，相对路径均按仓库根目录解析。除原有模型调用和 manifest 外，保存 `persona.json`、`virtual_user_config.json`、`virtual_user_calls.json` 和 `conversation.json`（人设、状态、逐轮动作及用户/助手正文）；失败或中断保留已有记录。这是终端教学演示入口。

VS Code 调试：在“运行和调试”中选择 `PaperTrail: 调试 code001_fakeuser`，按 F5。默认参数为 `--turns 3 --seed 42`，可在 [.vscode/launch.json](../../.vscode/launch.json) 的 `args` 中修改；解释器和环境配置沿用 `code001` 的调试入口。

两个教学脚本的调试入口在 `NO_PROXY` / `no_proxy` 中加入 `api.deepseek.com,huggingface.co,hf.co`，让模型和论文工具直连，避免 VS Code 继承的不可用代理导致模型 `APIConnectionError` 或工具“网络请求失败”；其他域名仍沿用原有代理配置。若修改 API 域名，需要同步调整此项。

## CodeBuddy CLI 教师：MCP 工具服务（进行中）

目标：不走 DeepSeek API，改用 CodeBuddy Code CLI（无头模式）背后的模型充当教师，在与小埋相同的工具环境里采集轨迹。CLI 只能通过 MCP 接入自定义工具，所以先把 5 个论文工具包装成 MCP 服务。原有 AgentScope + DeepSeek 方式保持不变，CodeBuddy 是新增的采集后端，用法见 [02_dataset.md](02_dataset.md#codebuddy-cli-后端不走-deepseek-api)。

- [x] [codebuddy/mcp_server.py](../../agent/paper_trail/codebuddy/mcp_server.py)：stdio MCP 服务，复用 `PaperTools`、磁盘缓存和 AgentScope 生成的原工具 schema；每次调用追加写入 JSONL 日志。
- [x] [checks/check_mcp_server.py](../../agent/paper_trail/checks/check_mcp_server.py)：离线检查（内存 MCP 会话 + 模拟 HF 响应，不调模型、不联网）。
- [x] [codebuddy/session.py](../../agent/paper_trail/codebuddy/session.py)、[convert.py](../../agent/paper_trail/codebuddy/convert.py)、[virtual_user.py](../../agent/paper_trail/codebuddy/virtual_user.py)：CLI 会话驱动、CLI 输出 → 原格式记录、走 CLI 的虚拟用户；`collect.py --backend codebuddy`。
- [x] [checks/check_codebuddy.py](../../agent/paper_trail/checks/check_codebuddy.py)：用模拟 CLI 输出离线检查转换、`to_sft.py` 兼容、会话落盘、续聊与失败处理。
- [x] 真实小样试跑：1 场 3 轮，6 次模型调用均为 `deepseek-v4.1-flash`，约 3.1 积分；raw 重建与落盘一致，转出 6 条 SFT 样本。
- [x] 失败处理：失败轮只记用户发言；缺失或变化的 CLI 会话 ID 按失败处理；超时杀掉 CLI 整个进程组；raw 日志额外脱敏 `CODEBUDDY_*` 凭证与 Bearer 令牌。
- [x] CLI 输出改写临时文件，修复后期轮次 JSON 在 64KB 处被截断；采集支持单场失败重试与隔离、按 seed 断点续跑、`--batches`（见 [02_dataset.md](02_dataset.md#失败处理与断点续跑)）。
- [ ] 批量采集（seed 101–103 已完成，104 部分完成）。

小埋的系统提示已提取为 `runtime.SYSTEM_PROMPT` / `runtime.system_prompt()`，两种后端共用同一份。

与原小埋保持一致的约定：

| 项目 | 做法 |
| --- | --- |
| 工具名、描述、参数 | 由 AgentScope `Toolkit` 从 `tools.py` 生成，与原 Agent 发给模型的 schema 完全相同；CLI 中显示为 `mcp__papers__<工具名>` |
| 参数错误 | 不做 MCP 层校验，由 `tools.py` 返回原有的 `{"ok": false, ...}` |
| 工具异常 | 以普通文本 `Error: ...` 返回，与 AgentScope `Toolkit` 一致 |
| 并发 | 工具声明 `readOnlyHint`，CLI 可在同一轮并发执行，对应原小埋的 `parallel_tool_calls=True` |
| 缓存 | 共用 `data/paper_trail/cache/`，TTL 读 `agent.toml`，不需要 DeepSeek 密钥 |

服务由 CLI 按 `--mcp-config` 自动拉起。生成配置（路径按仓库根目录解析，写成绝对路径）：

```bash
agent/.venv/bin/python -m paper_trail.codebuddy.mcp_server \
  --print-config --log /tmp/cb_probe/mcp_tools.jsonl > /tmp/cb_probe/mcp.json
```

日志每行一次调用：`seq`、`tool`、`arguments`、`ok`、`error`、`output`、耗时与服务进程号，密钥脱敏。stdio 传输用 stdout 承载协议消息，服务端代码不要向 stdout 打印。

检查：

```bash
agent/.venv/bin/python -m unittest paper_trail.checks.check_mcp_server paper_trail.checks.check_codebuddy
```
