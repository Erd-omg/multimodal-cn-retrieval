# 中文图文跨模态检索系统 — 进度与 5 日落地规划

> 本文档面向「另一台电脑」的阅读者：快速理解项目现状 + 接下来 5 天怎么落地。
> 生成日期：2026-08-11 ｜ 详细环境 / 数据 / 命令见 [README.md](README.md)，本文是「现状 + 日程」。
> 技术选型：Chinese-CLIP（[OFA-Sys/Chinese-CLIP](https://github.com/OFA-Sys/Chinese-CLIP)，约 6k★，中文图文对比预训练）

---

## 1. 项目是什么（30 秒版）

一个「中文电商图文检索」演示系统：用对比学习把**商品图片**和**中文描述**编码进同一向量空间，实现三个功能：

1. **图→文**：上传图片 → 返回最相关的中文描述 + 相似度；
2. **文→图**：输入中文 → 返回最相关的图片；
3. **t-SNE 可视化**：观察图文嵌入是否对齐。

技术栈：PyTorch + Hugging Face `transformers.ChineseCLIPModel` + Gradio。
目的：作为保研科研经历，「小而精、流程闭环、能讲清楚」。

---

## 2. 当前进度（状态表）

### ✅ 已完成

| 项 | 说明 | 验证状态 |
|----|------|---------|
| 选题调研 | 5 个高星多模态项目对比（CLIP/BLIP/Chinese-CLIP/GroundingDINO/SD），选定 Chinese-CLIP | 已确认 |
| 代码骨架 | 713 行，train / eval / app / utils / models / data 齐全 | 已写完 |
| 数据预处理 | `prepare_data.py` 支持 TSV / CSV / Flickr30k-CN 三种格式 → train/val/test | 端到端测试通过 |
| 检索指标 | Recall@1/5/10 + MRR，图→文 / 文→图双向 | 单测通过 |
| t-SNE 可视化 | 中文标签渲染正常（已修复 matplotlib 中文乱码） | 单测通过 |
| 全部脚本 | 8 个模块语法检查通过 | 通过 |

### ⚠️ 尚未验证（必须在有 GPU 的机器上做）

- 从 HuggingFace 下载 Chinese-CLIP 权重并成功加载（开发机访问不了 huggingface.co）
- 真实微调训练
- Gradio 系统实际启动

### ❌ 尚未开始（就是下面的 5 日规划）

- D1 数据下载与零样本基线
- D3 微调
- D4 Gradio 系统
- D5 文档 / 报告 / 面试

---

## 3. 目录结构

| 路径 | 作用 |
|------|------|
| `train.py` | HF Trainer 对比学习微调（InfoNCE），支持冻结塔降显存 |
| `eval.py` | 评估 Recall@1/5/10、MRR |
| `app.py` | Gradio 三 Tab 演示系统 |
| `models/clip_wrapper.py` | 加载预训练 / 微调权重 |
| `utils/dataset.py` | 图片-文本 Dataset + Collator |
| `utils/retrieval.py` | 嵌入计算、指标、top-k 检索 |
| `utils/visualize.py` | t-SNE 可视化（含中文字体处理） |
| `data/prepare_data.py` | 原始数据 → 统一 CSV + 划分 |
| `run.sh` | 一键：基线 → 微调 → 再评估 |
| `data/README.md` | 数据获取：主路 MUGE / 备路 |

---

## 4. 原理速览（面试一句话版）

CLIP 用**双塔**结构：图像塔（ViT）编码图片、文本塔（BERT）编码中文。用**对比学习（InfoNCE）**拉近正样本对（图片 ↔ 它的描述）、推远同一 batch 里的负样本。最终图文进入同一向量空间，**余弦相似度 = 语义相关度**。Chinese-CLIP 是中文图文对预训练的版本，权重在 HuggingFace（`OFA-Sys/chinese-clip-vit-base-patch16`）。

---

## 5. 环境与数据（速查，详情见 README）

### 环境

```bash
conda create -n clip python=3.10 -y && conda activate clip
# 先按显卡 CUDA 版本装 PyTorch（示例 cu121，详见 https://pytorch.org）
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
# 国内网络慢时，先执行：
export HF_ENDPOINT=https://hf-mirror.com
```

验证 GPU：`python -c "import torch; print(torch.cuda.is_available())"`

### 数据（主路 + 备路）

- **主路**：MUGE 电商图文数据集（[天池](https://tianchi.aliyun.com/muge)，需注册下载）→ 用 `prepare_data.py` 转成 `data/annotations/*.csv`（训练取 3k~8k 对）
- **备路 1**：Flickr30k-CN（中文字幕版）
- **备路 2**：自建 500~1000 对中文图文

---

## 6. 5 日规划（具体到命令与验收）

### D1 — 环境 + 数据 + 零样本基线（约 4~6 小时）

- [ ] 装好环境（见上）
- [ ] 下载 MUGE，转成统一数据：
  ```bash
  python data/prepare_data.py --input /path/to/muge_train.tsv \
        --images_dir /path/to/muge_images --limit 6000 --output_dir data/annotations
  ```
- [ ] 跑零样本基线（不训练，验证环境）：
  ```bash
  python eval.py --csv data/annotations/test.csv
  ```
- ✅ **验收**：打印出图→文 / 文→图两个方向的 R@1/5/10、MRR。**把数字记为基线**。

### D2 — 理解原理 + 数据检查（约 3 小时）

- [ ] 读 `train.py` 里 InfoNCE 注释；理解 CLIP 双塔结构
- [ ] 检查数据：`train.csv` 条数、样例图片、中文是否正常
- [ ] 确认 GPU 可用（上面验证命令）
- ✅ **验收**：能说清「为什么对比学习能让图文对齐」；数据 loader 能跑一个小 batch

### D3 — 微调 + 对比实验（GPU 训练约 1~3 小时）

- [ ] 微调（12~16GB：batch 32；8GB：batch 16 + `--freeze vision`）：
  ```bash
  python train.py --train_csv data/annotations/train.csv \
        --val_csv data/annotations/val.csv --output_dir output/finetuned
  ```
- [ ] 微调后评估，与基线对比：
  ```bash
  python eval.py --csv data/annotations/test.csv --checkpoint output/finetuned
  ```
- [ ] 把两组数字填进第 7 节表格
- ✅ **验收**：微调后（尤其图→文）R@1 明显高于零样本；记录 loss / Recall 曲线

### D4 — Gradio 系统 + demo 视频（约 3~4 小时）

- [ ] 启动演示系统（微调版）：
  ```bash
  python app.py --csv data/annotations/test.csv --checkpoint output/finetuned
  ```
- [ ] 浏览器打开 http://127.0.0.1:7860 ，测试三个 Tab
- [ ] 录 1 分钟演示视频（上传商品图→检索；输入「红色连衣裙」→出图）
- ✅ **验收**：三个 Tab 正常，视频录好

### D5 — 文档 + 报告 + 面试讲法（约 3 小时）

- [ ] README 回填实验结果对比表
- [ ] 写 3~5 页科研报告（问题→方法→实验→分析→结论）
- [ ] 按第 8 节背熟面试讲法；更新本文件的进度状态
- [ ] 把更新 push 到 GitHub
- ✅ **验收**：README 一键可复现；报告五段齐全；能脱稿讲 5 分钟

---

## 7. 实验记录表（D3 后回填）

| 模型 | 图→文 R@1 | 图→文 R@5 | 图→文 R@10 | 文→图 R@1 | 文→图 R@5 | 文→图 R@10 |
|------|-----------|-----------|------------|-----------|-----------|------------|
| 零样本（预训练） |  |  |  |  |  |  |
| 微调（全量） |  |  |  |  |  |  |
| 微调（冻结图像塔） |  |  |  |  |  |  |

预期结论：微调提升主要来自**领域适应**（电商 / 中文），且图→文方向提升通常更大。

---

## 8. 面试讲法（背诵版）

1. **问题**：中文电商图文检索，难点在中文语义与图像对齐、通用模型对电商域是外行。
2. **方法**：对比学习双塔 + InfoNCE，用中文电商图文对做域微调。
3. **实验**：零样本 vs 微调的 R@1/5/10；冻结塔消融；图→文 / 文→图双向报告。
4. **分析**：提升来自领域适应；t-SNE 展示图文嵌入相互靠近。
5. **结论 / 展望**：更大中文数据、视频 / 音频模态、FAISS 大规模检索。

可能被追问：对比损失为什么用对称交叉熵？温度系数 `logit_scale` 的作用？负样本不够怎么办？→ 答案在 README 常见问题 + 原理部分。

---

## 9. 关键注意事项（踩坑清单）

- **8GB 显存**：`--freeze vision --batch_size 16 --epochs 1`
- **基线公平性**：基线用「Chinese-CLIP 零样本」，别用英文 CLIP 对比（混淆变量）
- **HF 下载慢**：`export HF_ENDPOINT=https://hf-mirror.com`
- **天池注册**：提前做，数据可能几 GB
- **不要提交大文件**：`.gitignore` 已排除 `output/`、`data/annotations/`、`data/images/`
- **文本乱码**：终端用 UTF-8；Gradio 直接输入中文即可
