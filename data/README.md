# 数据准备说明（主路 / 备路）

目标：产出一个统一格式的 CSV（两列：`image_path,text`），再切分成
`data/annotations/train.csv / val.csv / test.csv`。所有脚本都读这个格式。

推荐数据量：训练 **3000~8000 对**、验证 500~1000、测试 500~1000（够小、跑得快、显存低）。

---

## 主路：MUGE 电商图文数据集（推荐）

- 来源：阿里天池官方 —— https://tianchi.aliyun.com/muge （需注册账号后下载）
- 内容：约 30 万「电商商品图片 + 中文描述」对，中文场景，最适合做检索 Demo。
- 用法：
  1. 在天池下载 MUGE 检索数据（一般包含 `muge_train.tsv` / `muge_valid.tsv` 等）。
  2. 把图片解压到一个目录，比如 `data/muge/images/`。
  3. 若原始 tsv 里是 `图片名<TAB>描述`，但图片在子目录，先处理成通用格式：
     ```bash
     python data/prepare_data.py --input /path/to/muge_train.tsv \
             --images_dir data/muge/images \
             --limit 6000 --output_dir data/annotations
     ```
  4. 如果 MUGE 原始文件字段不是「图片路径 + 描述」两列，先用任意方式转成
     一行 `<图片路径><TAB><中文描述>` 的 tsv 再跑上面的命令。

> 注意：MUGE 原始检索数据的列可能包含 id / 图片 url / 描述等字段，
> 若为 URL 需先批量下载成图片文件（可写个小脚本用 `requests` 下载）。
> 描述里的广告/促销文案可用正则简单清洗，但不是必须的。

---

## 备路 1：Flickr30k-CN（中文版图片描述）

- 字幕：Chinese-CLIP 仓库 README 提供的 Flickr30k-CN 字幕下载链接；
  或搜索引擎搜 "Flickr30k-CN 中文标注下载"。
- 图片：Flickr30k 图片集（约 31GB，较大；也可只用其中一部分）。
- 用法：
  ```bash
  # 字幕格式为：图片名#编号<TAB>中文字幕
  python data/prepare_data.py --input /path/to/flickr30k-cn.txt \
          --images_dir /path/to/flickr30k_images \
          --limit 5000 --output_dir data/annotations
  ```

---

## 备路 2：自建小型中文图文对（最简单、无版权风险最低）

1. 从公开可商用的图片集（如 Kaggle 的 Fashion 数据集、公开电商图库）取几百到一千张图。
2. 手动或批量给每张图写一句中文描述（几百对手工标注约 1~2 小时，够小规模验证）。
3. 存成两列 csv：`image_path,text`，然后：
   ```bash
   python data/prepare_data.py --input my_data.csv --output_dir data/annotations
   ```

---

## 统一 CSV 格式示例

```
image_path,text
data/muge/images/000001.jpg,白色短袖T恤 简约百搭
data/muge/images/000002.jpg,红色连衣裙 夏季新款
```
