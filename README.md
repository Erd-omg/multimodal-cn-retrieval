# 中文图文跨模态检索系统

基于 **Chinese-CLIP**（[OFA-Sys/Chinese-CLIP](https://github.com/OFA-Sys/Chinese-CLIP)，约 6k★）的中文图文双向检索 Demo，用对比学习把图片与中文描述编码进同一向量空间，支持：

- **图→文检索**：上传一张图片，返回最相关的中文描述；
- **文→图检索**：输入一句中文，返回最相关的图片；
- **嵌入空间可视化**：t-SNE 观察图文是否对齐。

> 这是为保研科研经历设计的「小而精」项目：**问题定义 → 数据/技术选型 → 实验 → 分析 → 结论**闭环完整。
> 全流程可在 RTX 30/40 系笔记本 GPU（8~16GB）上 5 天内跑通。

---

## 目录结构

```
multimodal-cn-retrieval/
├── data/
│   ├── prepare_data.py      # 把原始图文数据统一成 train/val/test CSV
│   └── README.md            # 数据获取：主路(MUGE) / 备路(Flickr30k-CN/自建)
├── models/
│   └── clip_wrapper.py      # 加载预训练/微调后的 Chinese-CLIP
├── utils/
│   ├── dataset.py           # 图片-文本 Dataset + Collator
│   ├── retrieval.py         # 嵌入计算、Recall@k、MRR、top-k 检索
│   └── visualize.py         # t-SNE 可视化
├── train.py                 # 对比学习微调（InfoNCE）
├── eval.py                  # 检索指标评估
├── app.py                   # Gradio 演示系统（3 个 Tab）
├── run.sh                   # 一键：基线→微调→再评估
├── requirements.txt
└── README.md
```

---

## 一、环境安装

建议 **Python 3.10+**，先装好 NVIDIA GPU 驱动 + CUDA 对应的 PyTorch。

```bash
# 创建环境
conda create -n clip python=3.10 -y
conda activate clip

# 安装 PyTorch（先按 https://pytorch.org 选 CUDA 版本，如 cu121）
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 安装其它依赖
pip install -r requirements.txt
```

验证 GPU 可用：
```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

> 首次运行会自动从 HuggingFace 下载 Chinese-CLIP 预训练权重（约 1GB）。
> 国内网络慢的话，可在 HuggingFace 官网配好镜像环境变量 `HF_ENDPOINT=https://hf-mirror.com` 后重试。

---

## 二、数据准备

详细说明见 [data/README.md](data/README.md)。一句话流程：

```bash
# 例：MUGE 电商图文（主路，取 6000 对）
python data/prepare_data.py --input /path/to/muge_train.tsv \
        --images_dir /path/to/muge_images --limit 6000 \
        --output_dir data/annotations
```

生成：`data/annotations/train.csv / val.csv / test.csv`（两列 `image_path,text`）。

---

## 三、快速开始（对应 5 天计划）

### 第 1 步：零样本基线（D1 验收）
```bash
python eval.py --csv data/annotations/test.csv
```
应输出两个方向的 Recall@1/5/10 与 MRR。**把这个结果记为基线**，用于后续对比。

### 第 2 步：微调（D3 验收）
```bash
# 12~16GB 显存
python train.py --train_csv data/annotations/train.csv \
        --val_csv data/annotations/val.csv \
        --output_dir output/finetuned

# 8GB 显存：冻结图像塔，只微调文本塔
python train.py --train_csv data/annotations/train.csv \
        --val_csv data/annotations/val.csv \
        --output_dir output/finetuned_freeze \
        --freeze vision --batch_size 16
```

### 第 3 步：微调后评估（对比实验）
```bash
python eval.py --csv data/annotations/test.csv --checkpoint output/finetuned
```
把结果和基线填进下方**实验对比表**。

### 第 4 步：启动演示系统（D4 验收）
```bash
python app.py --csv data/annotations/test.csv --checkpoint output/finetuned
```
浏览器打开 http://127.0.0.1:7860 ，上传图片 / 输入中文，即可交互检索。

> 想一键跑完 1~3 步：`bash run.sh data/annotations`

---

## 四、实验对比表（面试/报告用）

| 模型 | 图→文 R@1 | 图→文 R@5 | 图→文 R@10 | 文→图 R@1 | 文→图 R@5 | 文→图 R@10 |
|------|-----------|-----------|------------|-----------|-----------|------------|
| 零样本（预训练 Chinese-CLIP） | ？ | ？ | ？ | ？ | ？ | ？ |
| 微调（全量，2 epoch） | ？ | ？ | ？ | ？ | ？ | ？ |
| 微调（冻结图像塔） | ？ | ？ | ？ | ？ | ？ | ？ |

预期结论：微调后指标明显提升，且**图→文方向**提升往往更大——
因为通用预训练模型对「电商/中文」域是外行，微调是**领域适应**（domain adaptation）。

---

## 五、科研报告要点（怎么讲）

1. **问题定义**：中文图文跨模态检索（电商场景），难点是中文语义与图像对齐、通用模型对电商域适应差。
2. **方法**：对比学习双塔（InfoNCE），图像塔编码图片、文本塔编码中文，对称交叉熵拉近正样本对。
3. **实验**：零样本 vs 微调的 Recall@1/5/10 对比；加冻结塔消融；分图→文/文→图两个方向报告。
4. **分析**：提升主要来自领域适应；t-SNE 展示图文嵌入相互靠近。
5. **结论/展望**：扩展到更大中文数据、更多模态（视频/音频）、大规模 FAISS 检索。

---

## 六、常见问题

- **显存不够（8GB）**：加 `--freeze vision --batch_size 16 --epochs 1`；eval/app 无此问题。
- **文本乱码 / 输入不了中文**：Gradio 文本框直接输入中文即可，注意终端编码 UTF-8。
- **模型下载失败**：配置 HuggingFace 国内镜像 `export HF_ENDPOINT=https://hf-mirror.com`。
- **CPU 也能跑**：eval/app 会退化为 CPU（慢但能跑）；训练强烈建议 GPU。
- **数据是英文的？** 本项目针对中文；若只有英文数据，可换英文 CLIP（模型 ID 换成 `openai/clip-vit-base-patch32`）。

---

## 七、下一步可做的改进（面试加分）

- 用 **FAISS** 建索引，把检索规模做到十万级并报告检索耗时。
- 加**中文分词/停用词**清洗，或对描述做同义改写数据增强。
- 对比 **ViT-B/16 vs ViT-B/32** 的精度/速度权衡。
- 加一个 **多模态推荐** 模块（检索 + 相似商品推荐）。
