# agnetRL_SFT

- **Day 01（3B 入门跑通）**：[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/caititty/agnetRL_SFT/blob/main/day01.ipynb)
- **Day 02（7B + 5k 真实数据混训 + Assistant-Only Loss + 自动评测）**：[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/caititty/agnetRL_SFT/blob/main/day02_7b_mix_sft.ipynb)
- **Day 03（手写纯 PyTorch DAPO / Dr.GRPO · `nvidia/When2Call` SFT → RL 闭环）**：[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/caititty/agnetRL_SFT/blob/main/day03_grpo_rl.ipynb)

面向 **Colab Pro（L4 / A100）+ GitHub + Google Drive** 的 Agent 后训练（SFT + DAPO/GRPO）自动化工程：代码由 GitHub 管理，数据集缓存、断点 Checkpoint、训练曲线与 LoRA 权重持久化在 Google Drive，彻底告别每次断连重跑。

## 实验消融结果（`nvidia/When2Call test/mcq` 48 题均衡留出集）

在 `Qwen/Qwen2.5-7B-Instruct` 上完成 **SFT 冷启动 → 标准 TRL GRPO → 手写纯 PyTorch DAPO/Dr.GRPO** 四方消融对比（所有实验均在单卡 L4 / A100 可复现，原始结果见 [results/ablation_when2call_48.json](results/ablation_when2call_48.json)）：

| 模型阶段 | 调用决策准确率 (48题) | 工具名准确率 (16题) | 防幻觉不乱调 (32题) | 平均 `<think>` 长度 | 平均总输出长度 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BASE-7B** | 24/48 (50.0%) | **15/16 (93.8%)** | 9/32 (28.1%) | 0 chars | 167 chars |
| **SFT-7B** (5k 混训 + Assistant-Only Loss) | 31/48 (64.6%) | 12/16 (75.0%) | 19/32 (59.4%) | 934 chars | 1061 chars |
| **SFT + TRL-GRPO** (4维 RLVR 规则奖励) | 36/48 (75.0%) | 14/16 (87.5%) | 22/32 (68.8%) | 566 chars | 824 chars |
| **SFT + 手写 DAPO/Dr.GRPO** (Clip-Higher + 动态采样 + Token-Level Loss) | **41/48 (85.4%)** | 13/16 (81.2%) | **27/32 (84.4%)** | **387 chars (-58.6%)** | **584 chars (-45.0%)** |

> 关键发现：
> - 手写纯 PyTorch DAPO/Dr.GRPO 相比 BASE-7B 决策准确率 **+35.4%**、防幻觉率 **+56.3%**；相比标准 TRL-GRPO 决策准确率再涨 **+10.4%**、防幻觉率再涨 **+15.6%**、`<think>` 思考冗余再压缩 **31.6%**（相对 SFT 压缩 **58.6%**）；
> - 训练全程开启 Dynamic Sampling 自动跳过 `34/240 (14.2%)` 零优势无效组，在同款 L4 GPU 上耗时比 TRL-GRPO 缩短 **22.4%**（97.7 min vs 125.8 min），且策略熵稳定在 `0.43 ~ 0.46` 无熵崩。

![DAPO Training Curves](results/dapo_curves.png)

## 目录结构

```text
agnetRL_SFT/
├── day01.ipynb                # Day 01：3B 入门全流程（24 条样例）
├── day02_7b_mix_sft.ipynb     # Day 02：7B 真实混训（hcnote + ToolMind 共 5,000 条）
├── day03_grpo_rl.ipynb        # Day 03：手写纯 PyTorch DAPO / Dr.GRPO（nvidia/When2Call）
├── requirements.txt           # 依赖列表
├── configs/
│   ├── sft_lora.yaml          # Day 01：Qwen2.5-3B-Instruct 配置
│   ├── sft_7b_mix_5k.yaml     # Day 02：Qwen2.5-7B-Instruct + 5k 混训 + Assistant-Only Loss
│   ├── dapo_7b_when2call.yaml # Day 03：纯 PyTorch DAPO / Dr.GRPO 配置（Clip-Higher + 动态采样）
│   └── grpo_7b_when2call.yaml # Day 03（可选消融）：标准 TRL GRPO 基线配置
├── data/
│   └── agent_sft_sample.jsonl # 24 条 Agent 工具调用 + 思考链 SFT 示例数据
└── src/
    ├── data_utils.py          # 多数据源流式混合、Qwen2.5 模板归一化、Assistant-Only Mask
    ├── train_sft.py           # SFTTrainer 训练脚本（自动断点续训 + A100 自动加速）
    ├── grpo_rewards.py        # 4 维可验证规则奖励函数（RLVR）
    ├── train_dapo_custom.py   # 手写纯 PyTorch DAPO / Dr.GRPO 引擎（脱离 TRL 黑盒）
    ├── train_grpo.py          # 标准 TRL GRPO 基线脚本（便于消融对比）
    ├── eval.py                # 自动化 Agent 评测打分（JSON/工具/参数/防幻觉）
    ├── eval_when2call.py      # nvidia/When2Call 留出测试集评测（SFT vs SFT+DAPO/GRPO）
    └── infer.py               # 推理、Base vs SFT 对比、LoRA 合并导出
```

## Google Drive 持久化目录

已在你的 Google Drive 中建好 `MyDrive/agnetRL_SFT/`：

```text
MyDrive/agnetRL_SFT/
├── checkpoints/   # 训练中间断点（Colab 断连后自动恢复）
├── models/        # 最终保存的 LoRA Adapter（下次打开直接加载，无需重训）
└── data/          # 较大的自定义数据集放这里（不占 GitHub 空间）
```

> 基座模型默认缓存在 Colab 本地高速 NVMe SSD（3B 模型下载约 25 秒，避免 Google Drive FUSE 对 HF 符号链接与 `safetensors` mmap 造成损坏）。

## 日常使用流程

1. **首次训练**：在 Colab（选择 **L4** 或 **A100** GPU）打开 `day01.ipynb`，依次运行 **Step 1 → Step 5**。
2. **下次打开直接用（不重训）**：只运行 **Step 1 → Step 2 → Step 5**，直接从 Drive 加载已保存的 LoRA 权重进行推理测试。
3. **本地改代码同步到 Colab**：本地修改 `src/` 或 `configs/` 后 `git push`，Colab 里重新点一下 **Step 1** 自动 `git pull` 生效。
4. **进阶升级 7B / 自定义数据**：
   - 换 7B 模型：修改 `configs/sft_lora.yaml` 中的 `model_name: Qwen/Qwen2.5-7B-Instruct` 和新的 `run_name`（脚本会根据显存自动切换 4-bit QLoRA / bf16 LoRA）。
   - 换自定义数据：将 `.jsonl`（每行 `{"messages": [...]}`）放到 Drive 的 `data/` 目录，再把 `dataset_path` 指向该路径即可。
