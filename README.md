# 中文图文跨模态检索系统

基于 **Chinese-CLIP**（[OFA-Sys/Chinese-CLIP](https://github.com/OFA-Sys/Chinese-CLIP)，约 6k★）的中文图文双向检索 Demo，用对比学习把图片与中文描述编码进同一向量空间，支持：

- **图→文检索**：上传一张图片，返回最相关的中文描述；
- **文→图检索**：输入一句中文，返回最相关的图片；
- **嵌入空间可视化**：t-SNE 观察图文是否对齐。

> 这是为保研科研经历设计的「小而精」项目：**问题定义 → 数据/技术选型 → 实验 → 分析 → 结论**闭环完整。
> 实测 RTX 3050 Laptop（4GB 显存）可完成全流程推理 & 冻结/轻量微调。

---

## 目录结构

```
multimodal-cn-retrieval/
├── data/
│   ├── prepare_data.py      # 把原始图文数据统一成 train/val/test CSV
│   ├── convert_muge.py      # MUGE 数据集专用：base64 解码 + pair 匹配
│   └── README.md            # 数据获取说明
├── models/
│   └── clip_wrapper.py      # 加载预训练/微调后的 Chinese-CLIP
├── utils/
│   ├── dataset.py           # 图片-文本 Dataset + Collator
│   ├── retrieval.py         # 嵌入计算、Recall@k、MRR、top-k 检索
│   │                        #   + alignment() / uniformity() 空间质量
│   └── visualize.py         # t-SNE 可视化
├── analysis/
│   ├── embedding_quality.py # Alignment & Uniformity 四模型对比（含 LoRA）
│   ├── error_analysis.py    # 检索难度分层 + 错误模式归类
│   ├── text_augment_exp.py  # 短文本 PRF 增强实验（基线）
│   └── llm_text_augment.py  # LLM 语义级短文本扩充（DeepSeek）
├── train.py                 # 对比学习微调（InfoNCE）
├── eval.py                  # 检索指标评估
├── app.py                   # Gradio 演示系统（3 个 Tab）
├── run.sh                   # 一键：基线→微调→再评估
├── requirements.txt
└── README.md
```

---

## 一、环境安装

**Python 3.10+**，NVIDIA GPU 驱动 + CUDA（RTX 30/40 系均可）。

```bash
# 创建环境
conda create -n clip python=3.10 -y
conda activate clip

# 安装 PyTorch（CUDA 12.4，向前兼容 13.x 驱动）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 安装其它依赖
pip install -r requirements.txt
```

验证 GPU 可用：
```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

> 首次运行会自动从 HuggingFace 下载 Chinese-CLIP 预训练权重（约 1GB）。
> 国内网络慢时：`export HF_ENDPOINT=https://hf-mirror.com`

---

## 二、数据准备

### 主路：MUGE 电商图文数据集

1. 注册 [天池](https://tianchi.aliyun.com/muge)，下载 MUGE 检索数据集
2. 将 TSV/JSONL 文件放到 `data/muge_raw/` 下
3. 运行转换脚本（解码 base64 图片 + 生成标准 CSV）：

```bash
python data/convert_muge.py \
    --raw_dir data/muge_raw \
    --output_dir data/annotations \
    --images_dir data/muge_images \
    --limit 6000
```

生成：`data/annotations/train.csv / val.csv / test.csv`（两列 `image_path,text`），
图片解码到 `data/muge_images/`。

### 备路：自建数据 / Flickr30k-CN

```bash
python data/prepare_data.py --input my_data.tsv --output_dir data/annotations --limit 3000
```

---

## 三、快速开始

### 第 1 步：零样本基线
```bash
export HF_ENDPOINT=https://hf-mirror.com
python eval.py --csv data/annotations/test.csv
```
输出图→文 / 文→图两个方向的 Recall@1/5/10 与 MRR。

### 第 2 步：微调
```bash
# LoRA 参数高效微调（推荐：4GB 显存，仅 1.18M 可训参数）
python train.py --train_csv data/annotations/train.csv \
    --val_csv data/annotations/val.csv \
    --output_dir output/lora \
    --lora --batch_size 4 --epochs 1

# 4GB 显存：冻结图像塔
python train.py --train_csv data/annotations/train.csv \
    --val_csv data/annotations/val.csv \
    --output_dir output/finetuned \
    --freeze vision --batch_size 4 --epochs 1

# 12GB+ 显存：全量微调
python train.py --train_csv data/annotations/train.csv \
    --val_csv data/annotations/val.csv \
    --output_dir output/finetuned
```

### 第 3 步：微调后评估
```bash
python eval.py --csv data/annotations/test.csv --checkpoint output/finetuned
```

### 第 4 步：启动演示系统
```bash
python app.py --csv data/annotations/test.csv
```
浏览器打开 http://127.0.0.1:7860

### 第 5 步（可选）：一键流程
```bash
bash run.sh data/annotations
```

---

## 四、实验对比表

**实验配置**：MUGE 电商图文 6000 对（train 4800 / val 600 / test 600），云端 RTX 4090 24GB（seed=42，fp16，同机同版本复现）。共 26 组（零样本 + 16 主配置 + 3 变量隔离对照 + 6 组 3-seed 误差棒），并附 McNemar + Bootstrap 显著性检验。

| 模型 | 图→文 R@1 | 图→文 R@5 | 图→文 R@10 | 文→图 R@1 | 文→图 R@5 | 文→图 R@10 |
|------|-----------|-----------|------------|-----------|-----------|------------|
| 零样本（预训练 Chinese-CLIP） | 0.5917 | 0.8150 | 0.8717 | 0.5833 | 0.8217 | 0.8800 |
| 冻结图像塔 bs=4 (2e-5/1ep) | 0.5817 | 0.8300 | 0.8850 | 0.5683 | 0.8217 | 0.8867 |
| 冻结文本塔 bs=4 (2e-5/1ep) | 0.4117 | 0.7183 | 0.8133 | 0.4783 | 0.7383 | 0.8133 |
| 全量 bs=2 (1e-5/1ep) | 0.4250 | 0.6883 | 0.7733 | 0.4150 | 0.7083 | 0.7950 |
| 全量 bs=2 (2e-5/2ep) | 0.2400 | 0.4917 | 0.6100 | 0.2650 | 0.5083 | 0.6183 |
| 全量 bs=4 (1e-5/1ep) | 0.4933 | 0.7900 | 0.8517 | 0.5167 | 0.7667 | 0.8633 |
| 全量 bs=4 (5e-5/1ep) ⚠️ | 0.0000 | 0.0133 | 0.0267 | 0.0067 | 0.0117 | 0.0317 |
| 全量 bs=8 (1e-5/1ep) | 0.5517 | 0.8083 | 0.8900 | 0.5350 | 0.8100 | 0.8900 |
| 全量 bs=16 (1e-5/1ep) | 0.5817 | 0.8333 | 0.8917 | 0.5700 | 0.8417 | 0.8933 |
| 全量 bs=32 (1e-5/1ep) | 0.5850 | 0.8233 | 0.8783 | 0.5683 | 0.8267 | 0.8850 |
| 全量 bs=32 (2e-5/2ep) | 0.5717 | 0.8233 | 0.8867 | 0.5483 | 0.8167 | 0.8967 |
| 全量 bs=64 (1e-5/1ep) | 0.6000 | 0.8200 | 0.8933 | 0.5983 | 0.8417 | 0.8833 |
| 全量 bs=64 (2e-5/2ep) | 0.5617 | 0.8250 | 0.8900 | 0.5750 | 0.8283 | 0.8950 |
| **LoRA r=16 bs=4 (5e-5/1ep)** | **0.6167** ✨ | **0.8367** | **0.8950** | **0.6000** ✨ | **0.8467** | **0.8900** |
| LoRA r=16 bs=4 (1e-5/1ep) | 0.6000 | 0.8200 | 0.8833 | 0.5950 | 0.8200 | 0.8883 |
| LoRA r=16 bs=32 (5e-5/1ep) | 0.6000 | 0.8217 | 0.8900 | 0.6017 | 0.8317 | 0.8883 |
| LoRA r=4 bs=4 (5e-5/1ep) | 0.6150 | 0.8350 | 0.8967 | 0.6050 | 0.8450 | 0.8850 |
| LoRA r=8 bs=4 (5e-5/1ep) | 0.6117 | 0.8350 | 0.8933 | 0.6017 | 0.8483 | 0.8917 |
| LoRA r=32 bs=4 (5e-5/1ep) | 0.6150 | 0.8350 | 0.8967 | 0.6000 | 0.8483 | 0.8917 |
| LoRA r=64 bs=4 (5e-5/1ep) | 0.6133 | 0.8317 | 0.8950 | 0.6050 | 0.8500 | 0.8883 |

**3-seed 误差棒**（关键三格各跑 seed=42/123/2026，图→文 R@1）：

| 格子 | seed=42 | seed=123 | seed=2026 | mean ± std |
|------|---------|----------|-----------|-----------|
| 全量 bs=4 (1e-5/1ep) | 0.4933 | 0.5033 | 0.5050 | 0.5005 ± 0.0063 |
| 全量 bs=64 (1e-5/1ep) | 0.6000 | 0.5950 | 0.5900 | 0.5950 ± 0.0050 |
| LoRA r=16 bs=4 (5e-5/1ep) | 0.6167 | 0.6033 | 0.6083 | 0.6094 ± 0.0068 |

### 结论与分析

**核心发现：batch size 是主因，低秩约束是放大器，lr 是坍缩触发器。**

1. **Chinese-CLIP 零样本能力很强**（R@1≈59%）：预训练 3.4 亿中文图文对已覆盖电商域，说明预训练阶段的领域覆盖远比小规模下游微调重要。

2. **batch size 是决定全量微调成败的主因**：全量 bs=2 时 InfoNCE 每步仅 1 个负样本（退化为二分类），R@1 崩到 0.425；补上 bs=4/8/16 后得到近乎单调的修复曲线 bs={2,4,8,16,32,64}→R@1={0.425, 0.493, 0.552, 0.582, 0.585, 0.600}。但显著性检验显示 bs=64@1e-5 的 0.6000 与零样本 0.5917 **差异不显著（McNemar p=0.59）**——大 batch 是「修复到追平零样本」，而非「超越」。

3. **lr 是坍缩触发器（单变量证据）**：同样 bs=4，lr 从 1e-5 提到 5e-5，R@1 从 0.493 **直接崩到 0.000**（检索退化到随机水平）。A&U 显示此时 Uniformity→0（-0.062），双塔各自坍缩到一个点、且两点相互分离——这是与 bs=2「语义稀释」截然不同的第二种失效模式：**模态坍缩**。

4. **低秩约束是放大器，且让模型对 lr 免疫**：LoRA 在 lr∈{1e-5,5e-5} 下都稳定在 0.60~0.62（差异 p=0.13 不显著），而全量在同一 lr 区间从 0.493 崩到 0.000。这**排除了「+12.3pp 是 lr 更高」的替代解释**——LoRA 的收益来自低秩约束本身（rank 消融 r=4~64 平线也印证），且低秩约束让模型对 lr 免疫。LoRA bs=32 持平 0.6000，说明 LoRA 与大 batch 是两条正交路径。

5. **视觉塔是梯度噪声的主要来源**：冻结文本塔（只更新视觉塔）R@1 崩到 0.4117（-18pp），而冻结图像塔（只更新文本塔）仅 -1.0pp。单独动 ViT 是三种微调里最危险的，这解释了为什么 LoRA 约束视觉塔的 Q/V 能保护结构。

6. **显著性检验定案**：LoRA vs 全量 bs4 的 +12.3pp 高度显著（p≈0，CI [+9.0,+15.5]）；LoRA vs 零样本 +2.5pp 在 I→T 方向边际显著（p=0.044）、T→I 方向不显著（p=0.19），但 MRR 双向显著。

7. **3-seed 误差棒验证结论稳健**：关键三格 std≤0.7pp，远小于主要效应，结论对随机种子不敏感。

> 一句话：**batch size 是主因（bs2→64 单调修复灾难性遗忘），低秩约束是放大器（LoRA 对 lr 免疫、靠低秩约束压噪声仍最优），lr 是坍缩触发器（高 lr 全量微调直接模态坍缩）。**
> 面试讨论见本文「面试防御指南」章节。

### 深入分析：嵌入空间质量诊断

除基础检索指标外，项目提供四个深度分析脚本：

```bash
# Alignment & Uniformity 四模型对比（Wang & Isola, ICML 2020）
python analysis/embedding_quality.py \
    --csv data/annotations/test.csv \
    --checkpoint_frozen output/finetuned \
    --checkpoint_full output/finetuned_full \
    --checkpoint_lora output/lora

# 检索错误分层分析（难度分布 / 文本长度影响 / 错误归类）
python analysis/error_analysis.py \
    --csv data/annotations/test.csv

# 短文本语义增强实验（Pseudo-Relevance Feedback）
python analysis/text_augment_exp.py \
    --csv data/annotations/test.csv

# 负样本信息量分析（正/负相似度分布 + 直方图）
python analysis/negative_info_analysis.py \
    --csv data/annotations/test.csv

# LLM 语义级短文本扩充（DeepSeek-chat, 7-shot）
export DEEPSEEK_API_KEY="sk-xxx"
python analysis/llm_text_augment.py \
    --csv data/annotations/test.csv
```

**核心发现**：

1. **语义稀释 (A&U分析)**：全量微调 bs=2 的失效不是传统"表示塌缩"——Uniformity 反而改善，Alignment 恶化；而大 batch（bs=64）能把 A&U 拉回零样本附近，从嵌入空间层面印证"batch size 是主因"。

| 模型 | Alignment ↓ | Uniformity ↓ | 解读 |
|------|------------|-------------|------|
| 零样本 | 1.1095 | -1.6679 | 基线 |
| 冻结 bs=4 | 1.1725 | -2.2326 | 接近零样本 |
| 全量 bs=2 (1e-5/1ep) | 1.1953 | **-2.6053** | Alignment 恶化 + Uniformity 极端改善 → **语义稀释** |
| 全量 bs=4 (5e-5/1ep) | 1.2801 | **-0.0621** | Uniformity→0：双塔各自坍缩到点、两点分离 → **模态坍缩** |
| 全量 bs=8 (1e-5/1ep) | 1.1313 | -1.9207 | 背离开始缓解 |
| 全量 bs=64 (1e-5/1ep) | 1.1159 | -1.5434 | 大 batch 把 A&U 拉回零样本 |
| **LoRA bs=4** | **1.0965** ✨ | -1.8519 | Alignment 改善！低秩约束保护预训练结构 |
| LoRA bs=4 (1e-5) | 1.1043 | -1.7065 | 与 5e-5 几乎相同 → LoRA 对 lr 不敏感 |

> 完整 20 组 A&U 对比见 [docs/report.md §4.4](docs/report.md#44-嵌入空间质量诊断alignment--uniformity-分解)。

2. **负样本信息量不足**：零样本下正/负相似度差距仅 1.47×，74.6% 的负样本超过正样本最低相似度——自然分布包含大量 hard negatives，但小 batch 随机采样选不到。

| 指标 | 零样本 | 全量 bs=2 |
|------|--------|-----------|
| 正样本平均相似度 | 0.4453 | 0.4075 |
| 负样本平均相似度 | 0.3031 | 0.1666 |
| 正/负差距 | **1.47×** | 2.45× |

3. **文本长度显著影响**：短文本 (≤5字) R@1=48.8% vs 长文本 (>10字) R@1=70.8% — 差距 22pp。两阶段扩充实验：PRF（2-gram 拼接）退化至 45.1%（-7.4pp），LLM 语义改写（DeepSeek-chat, 7-shot）逆转至 **60.5%（+8.0pp）**——验证了"dense encoder 需语篇级扩充"的假设，与 PRF 对比净差 15.4pp。

4. **错误模式**：71.4% 检索错误是"完全语义丢失"（非近似混淆），模型存在明确电商域盲区。

5. **LLM 语义扩充**：用 DeepSeek-chat 做 7-shot 语篇级改写（KMeans 品类锚定 + 保守验证），短文本 R@1 从 52.5% → 60.5%（+8.0pp），全局 R@1 从 58.2% → 60.3%（+2.2pp）。与 PRF 对比：LLM 正向 +8.0pp vs PRF 负向 -7.4pp，净差 15.4pp。核心洞察：dense encoder 的 self-attention 将 token 纠缠编码——碎片拼接是噪声，语篇扩充才是信号。

详见 [docs/report.md §4](docs/report.md#四分析与讨论)。

---

## 五、面试准备（保研用）

> **完整的面试讲稿、FAQ（16 题含逐层追问）、PPT 大纲、白板代码题等，已迁移至**：[docs/interview_guide.md](docs/interview_guide.md)

速查索引：

| 你在找什么 | 跳转到 |
|-----------|--------|
| 5 分钟项目叙述结构 | [§7.1](docs/interview_guide.md#71-项目叙述结构5-分钟版) |
| "为什么微调没提升" 标准回答 | [§7.2](docs/interview_guide.md#72-为什么微调没提升的标准回答升级版) |
| 保研老师常见追问（16 题） | [§7.3](docs/interview_guide.md#73-保研老师常见追问16-题) |
| 白板代码题（InfoNCE / Recall@k） | [§7.4](docs/interview_guide.md#74-面试时可能的现场代码追问) |
| PPT 展示大纲（4 页） | [§8](docs/interview_guide.md#八ppt-展示大纲) |
| 科研报告（完整版） | [docs/report.md](docs/report.md) |
| Demo 录屏脚本 | [docs/demo_script.md](docs/demo_script.md) |

---

## 六、常见问题

- **显存不够（4GB）**：eval/app 无问题；train 推荐 `--lora --batch_size 4 --epochs 1`（1.18M 参数量，效果最优）；冻结微调 `--freeze vision --batch_size 4` 也可；全量微调不建议在 4GB 上做
- **微调为什么不提升**：全量微调 bs=2 每步仅 1 个负样本 → "语义稀释"（A&U 背离）。把 batch 提到 32/64 即可修复（bs=64@1e-5 R@1=0.6000 追平零样本，差异不显著）；LoRA 以 0.63% 参数在 bs=4 下即逆转（0.6167，+2.5pp）← 核心面试亮点：**batch size 是主因，低秩约束是放大器，lr 是坍缩触发器**
- **文本乱码 / 输入不了中文**：Gradio 文本框直接输入中文即可
- **模型下载失败**：配置 HuggingFace 国内镜像 `export HF_ENDPOINT=https://hf-mirror.com`
- **Windows 路径问题**：Gradio 图片路径自动转换，无需担心

---

## 七、下一步可做的改进（面试加分）

- ~~短文本语义增强~~ ✅ 已完成：LLM 改写将短文本 R@1 从 52.5% 提升至 60.5%（+8.0pp）
- ~~LoRA 参数高效微调~~ ✅ 已完成：r=16 仅 1.18M 参数（0.63%），R@1 61.67%（+2.5pp），全场最优
- ~~批量规模曲线~~ ✅ 已完成：云端全量 bs={2,4,8,16,32,64}×{1e-5/1ep, 2e-5/2ep} 六点修复曲线 + LoRA bs={4,32}，确认 **batch size 是主因、低秩约束是放大器**（bs2→64 单调修复灾难性遗忘；LoRA 与大 batch 是两条正交路径）
- ~~LoRA rank 消融~~ ✅ 已完成：r=4/8/16/32/64 @ bs=4 几乎一条平线（R@1 0.6117~0.6167），证明起作用的是「低秩约束」本身而非具体 rank
- ~~多 seed 误差棒~~ ✅ 已完成：关键三格 seed=42/123/2026，标准差 ≤0.7pp，结论稳健
- ~~变量隔离对照 + 显著性检验~~ ✅ 已完成：full bs4@5e-5 / LoRA@1e-5 / freeze-text 三格拆开 lr·参数量·冻结塔三处 confound；McNemar+Bootstrap 显著性检验定案（LoRA vs 全量 +12.3pp 显著、bs64「略超」不显著、LoRA 对 lr 免疫）
- **LoRA + MoCo 混合架构**：低秩约束抑制梯度噪声 + 动量队列提供负样本，两条正交路径叠加
- 用 **FAISS** 建索引，把检索规模做到十万级并报告检索耗时
- **硬负样本挖掘**（Hard Negative Mining）：错误分析显示 71.4% 是语义完全丢失，说明随机负样本信息量不足——主动找难例，与 LoRA 形成正交改进
- 对比 **ViT-B/16 vs ViT-B/32** 的精度/速度 Pareto 前沿
- 加一个**多模态推荐**模块（检索 + 相似商品推荐）
