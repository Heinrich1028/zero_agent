# PaperTrail 训练

目标：用构造轨迹蒸馏出的 SFT 数据，在本地 Qwen3.5-4B 上做 tool-calling Agent 微调（TRL + QLoRA）。

## 数据

```bash
# 用训练环境的 transformers 精确计算长度；--max-tokens 与训练 max_length 一致
cd training/paper_trail
uv run python ../../dataset/paper_trail_data/to_sft.py \
  --max-tokens 16384 \
  --model ../../model/Qwen/Qwen3.5-4B \
  --preview-template

# 自检
cd ../.. && agent/.venv/bin/python dataset/paper_trail_data/check_to_sft.py
```

每条样本 = 一次 teacher `llm_calls`：`prompt` 为本次调用前的全部消息，`completion` 为本次输出，另带 `tools`。格式与长度规则见 [02_dataset.md](02_dataset.md#批量采集日志转换)。

- Mask：prompt/completion 格式下 `train.py` 设 `assistant_only_loss=False`、`completion_only_loss=True`，只训练本次输出（工具调用或回复正文），历史 assistant 只作上下文；与下文 code002 示例口径一致。旧的 `messages` 格式文件仍按 `assistant_only_loss=True` 训练，会重复监督历史回复。
- **默认去掉** DeepSeek-Flash 的 `thinking` / `reasoning_content` / `reason`
- 训练侧强制 Qwen3.5 **nothinking**（`enable_thinking=False`）
- 超长在转换时处理：当前轮不动，先折叠旧轮（只留用户消息和最终回答），再丢最早轮，当前轮本身超长则丢样本。训练时不再发生截断。
- 原 DeepSeek 数据去 thinking 后长度约 p50≈26k / p90≈33k / max≈42k；CodeBuddy 数据不压缩时只算当前轮就有 34 条超过 16k（全量 1451 条，Qwen 分词器实测）

## Loss mask 教学示例（仅分词）

- [x] 转换与全量 mask 检查已合并到 [code002_to_sft.py](../../agent/paper_trail/simple/code002_to_sft.py)，不再保留独立 code003。运行命令、全量输出索引见 [02_dataset.md](02_dataset.md#simple-日志转换教学示例)。

示例使用模型原始 `tokenizer.apply_chat_template`，不手工修改模板、不切换 TRL 模板、不依赖 generation 标记。两次调用都传入完整 tools 和 `enable_thinking=False`：

1. 编码完整 messages，设置 `add_generation_prompt=False`。
2. 编码 `messages[:-1]`，设置 `add_generation_prompt=True` 得到 prompt。
3. 逐个检查 prompt token 是否等于完整 token 序列的前缀；不匹配直接报错。
4. prompt 部分 labels 设为 -100，只监督剩余的本次输出。

```python
assert full_ids[:len(prefix_ids)] == prefix_ids
labels = [-100] * len(prefix_ids) + full_ids[len(prefix_ids):]
loss_mask = [int(label != -100) for label in labels]
```

| 内容 | loss_mask | labels |
| --- | --- | --- |
| 工具 schema、system、user、工具返回、历史 assistant | 0 | -100 |
| 原生 assistant 生成前缀，包括空 think | 0 | -100 |
| 本次 tool call 的工具名、参数和格式 | 1 | 原 token ID |
| 本次无 tool call 的正文回复 | 1 | 原 token ID |
| 本次 assistant 结束标记 | 1 | 原 token ID |

有 tool_calls 的 assistant，其正文在 SFT 转换时清空，历史与本次输出一致。每份日志只监督最后一条 assistant；历史输出在对应的其他调用样本里监督。工具返回保留上下文角色，Qwen 将其渲染为 user / tool_response 包装，mask 仍为 0。

**think 边界统一：** 本地原始模板的空包装实际为 `<think>\n\n</think>\n\n`，保留原生换行和标签。它已经由 prompt 给出，所以当前所有样本的空 think 前缀都在 mask=0 部分。旧输出中出现 think 在 mask=1，是此前 TRL 全 assistant 标记版本的结果；紧凑 `<think></think>` 是此前手工模板版本的结果。这两种旧目录均已停止作为检查依据；它们的边界不能与当前批次混用。当前没有修改模型模板，也没有移除原生格式 token。

`attention_mask` 仍为 1，上下文继续参与模型计算。手算 causal loss 时，用 `logits[:, :-1]` 对齐 `labels[:, 1:]`，忽略 -100 并按有效目标数平均。传给 causal LM 的 labels 保持原长度，由模型内部移位。

生产 `train.py` 读取 `to_sft.py` 默认的 prompt/completion 文件时，由 TRL 按同样的前缀方法生成 completion mask（`assistant_only_loss=False`、`completion_only_loss=True`），只监督本次输出。`to_sft.py` 传 `--model` 时已逐条检查 prompt 是 token 前缀。旧的 `messages` 格式文件仍走 `assistant_only_loss=True`，会监督所有 assistant，与本示例口径不同。

仅运行相关回归检查：

```bash
training/paper_trail/.venv/bin/python training/paper_trail/check_loss_mask.py
```

## 训练（双卡 layer-split）

本机是 **RTX 3090 (24GB) + RTX 3060 (12GB)**。长序列不能靠 DDP「拼显存」；用 `device_map` **按层拆到两张卡**：

- 全部 **full_attention** 层 + 大部分层 → 3090
- 部分 **linear_attention** 层（28–30）→ 3060
- QLoRA 4-bit + gradient checkpointing + TRL chunked CE（已打补丁适配 PEFT/`device_map`）

实测（最长样本）：

| `max_length` | 双卡 QLoRA | 单卡 3090 QLoRA |
| --- | --- | --- |
| 16384 | 完整 epoch 默认（防碎片/偶发 OOM） | — |
| 20480 | 冒烟 OK，全量约 step 8 Triton OOM | OOM |
| 21504 | 单条探针 OK，全量易 OOM | OOM |
| 22528 / 32768 / 65536 | OOM | OOM |

因此默认 **`max_length=16384`**（双卡 layer-split + QLoRA）。`to_sft.py --max-tokens` 设为同一个值，样本在转换时就放得下，训练不截断。TRL 遇到超长样本会保留开头截断，截完没有监督 token 的样本会被直接丢弃，所以两边数值必须一致。

**注意：** 不要设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。在本机（NVML 驱动不匹配）会触发 `PeerToPeerAccess` / `nvmlInit` 断言。

```bash
cd training/paper_trail
uv sync
chmod +x run_train.sh

# 模板检查
CUDA_VISIBLE_DEVICES=0,1 ./run_train.sh --dry-run \
  --config ../../configs/paper_trail/train_qlora_16k.toml

# 冒烟（1 step）
CUDA_VISIBLE_DEVICES=0,1 ./run_train.sh \
  --config ../../configs/paper_trail/train_qlora_16k.toml \
  --max-steps 1 --max-samples 4

# 配置里的 train_jsonl 指向 datasets/sft/；训练 CodeBuddy 数据时加
#   --data ../../data/paper_trail/datasets/sft_codebuddy_16k/train.jsonl --output <新目录>

# 完整 1 epoch（双卡 QLoRA，max_length=16384）
mkdir -p ../../data/paper_trail/models/qwen35-4b-sft-qlora-16k
CUDA_VISIBLE_DEVICES=0,1 ./run_train.sh \
  --config ../../configs/paper_trail/train_qlora_16k.toml \
  2>&1 | tee ../../data/paper_trail/models/qwen35-4b-sft-qlora-16k/train.log

# 中断后从最近 checkpoint 恢复（save_steps=50）
CUDA_VISIBLE_DEVICES=0,1 ./run_train.sh \
  --config ../../configs/paper_trail/train_qlora_16k.toml \
  --resume \
  2>&1 | tee -a ../../data/paper_trail/models/qwen35-4b-sft-qlora-16k/train.log
```

配置（推荐）：[`configs/paper_trail/train_qlora_16k.toml`](../../configs/paper_trail/train_qlora_16k.toml)  
（同内容别名：[`train_qlora_32k.toml`](../../configs/paper_trail/train_qlora_32k.toml)，文件名保留历史探测痕迹）

- 基座：`model/Qwen/Qwen3.5-4B`
- 输出：`data/paper_trail/models/qwen35-4b-sft-qlora-16k/`
- 产物：`adapter/` + `train_metrics.json`
- 给 vLLM 用：`uv run python merge_lora.py` → `.../merged/`

备选短上下文单卡 bf16 LoRA：[`configs/paper_trail/train.toml`](../../configs/paper_trail/train.toml)（`max_length=4096`）。

## 检查清单

- [x] `to_sft.py`：去 thinking、保上下文、预算内智能压缩
- [x] `to_sft.py` 改为 prompt/completion 输出、按 Qwen 分词器放进 16k（当前轮不动，折叠 / 丢弃旧轮）；`train.py` 改为只监督本次输出
- [ ] 服务器上用新格式冒烟：确认 `load_dataset` 读回的 tool_calls 参数和 tools 定义里没有被补出来的 `None`（datasets 会把不同行里键不一致的嵌套字典合并成同一结构），再看 `template_preview.txt`
- [x] `apply_chat_template` tools / tool_call / tool_response
- [x] 双卡 QLoRA 冒烟（layer-split）；完整 epoch 默认 `max_length=16384`
- [x] 完整 1 epoch 写出最终 adapter + `train_metrics.json`（`train_loss≈0.557`，`epoch=1.0`；旧口径 assistant_only_loss）
- 校验：`./verify_artifacts.sh ../../data/paper_trail/models/qwen35-4b-sft-qlora-16k`
