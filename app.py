"""Gradio 系统：中文图文跨模态检索 Demo。

三个 Tab：
    1. 图→文检索：上传图片，返回最相关的中文描述 + 相似度。
    2. 文→图检索：输入中文描述，返回最相关的图片。
    3. 嵌入空间可视化：t-SNE 观察图文是否对齐。

用法：
    # 零样本版（用预训练权重）
    python app.py --csv data/annotations/test.csv
    # 微调版
    python app.py --csv data/annotations/test.csv --checkpoint output/finetuned

启动后浏览器打开 http://127.0.0.1:7860
"""
import argparse
import tempfile

import gradio as gr
import torch

from models.clip_wrapper import load_model_and_processor
from utils.dataset import load_csv
from utils.retrieval import encode_images, encode_texts, retrieve_topk
from utils.visualize import plot_tsne


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="作为检索库的数据 CSV（image_path,text）")
    parser.add_argument("--checkpoint", default=None, help="微调权重目录（None=零样本）")
    parser.add_argument("--model_id", default="OFA-Sys/chinese-clip-vit-base-patch16")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    # ---------- 加载检索库 ----------
    df = load_csv(args.csv)
    image_paths = df["image_path"].tolist()
    texts = df["text"].tolist()
    print(f">> 检索库共 {len(df)} 条（图片与描述一一对应）")

    print(">> 加载模型...", f"(checkpoint: {args.checkpoint})" if args.checkpoint else "(预训练=零样本)")
    model, processor, device = load_model_and_processor(args.model_id, args.checkpoint)

    # 预计算整个库的嵌入（启动时算一次，之后检索都是毫秒级）
    print(">> 预计算图片嵌入（文→图检索用）...")
    image_emb = encode_images(model, processor, image_paths, device)
    print(">> 预计算文本嵌入（图→文检索用）...")
    text_emb = encode_texts(model, processor, texts, device)

    # ---------- 三个 Tab 的回调函数 ----------
    def i2t_search(image_pil, topk: int):
        """上传图片 -> 返回 Top-k 相关中文描述。"""
        if image_pil is None:
            return []
        inputs = processor(images=image_pil.convert("RGB"), return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        with torch.no_grad():
            out = model.get_image_features(pixel_values=pixel_values)
            feat = out.pooler_output if hasattr(out, 'pooler_output') else out
            feat = feat / feat.norm(dim=-1, keepdim=True)
        idx, scores = retrieve_topk(feat.cpu(), text_emb, k=topk)
        return [(texts[i], round(float(score), 4)) for i, score in zip(idx, scores)]

    def t2i_search(text: str, topk: int):
        """输入中文描述 -> 返回 Top-k 相关图片。"""
        if not text.strip():
            return []
        text_inputs = processor(
            text=[text], return_tensors="pt", padding=True,
            truncation=True, max_length=52,
        )
        text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
        with torch.no_grad():
            out = model.get_text_features(**text_inputs)
            feat = out.pooler_output if hasattr(out, 'pooler_output') else out
            feat = feat / feat.norm(dim=-1, keepdim=True)
        idx, scores = retrieve_topk(feat.cpu(), image_emb, k=topk)
        return [(image_paths[i], f"相似度 {float(score):.4f}") for i, score in zip(idx, scores)]

    def tsne_tab(sample: int):
        """生成图文嵌入的 t-SNE 可视化图。"""
        tmp = tempfile.mktemp(suffix=".png")
        plot_tsne(image_emb, text_emb, sample=sample, save_path=tmp)
        return tmp

    # ---------- 界面 ----------
    with gr.Blocks(title="中文图文跨模态检索系统") as demo:
        gr.Markdown(
            "# 中文图文跨模态检索系统\n"
            "基于 **Chinese-CLIP** 的中文图文双向检索 Demo。\n\n"
            "原理：用对比学习把「图片」和「中文描述」编码进同一向量空间，"
            "语义相关的图文在空间里离得近。"
        )

        with gr.Tab("图→文检索"):
            gr.Markdown("上传一张图片，返回与它最相关的中文描述。")
            img_in = gr.Image(type="pil", label="上传图片")
            topk_i = gr.Slider(1, 10, value=5, step=1, label="返回条数")
            btn_i = gr.Button("检索", variant="primary")
            out_i = gr.Dataframe(headers=["相关描述", "相似度"], label="Top-k 结果")
            btn_i.click(i2t_search, [img_in, topk_i], out_i)

        with gr.Tab("文→图检索"):
            gr.Markdown("输入一句中文描述，返回与它最相关的图片。")
            txt_in = gr.Textbox(label="中文描述", placeholder="例如：红色连衣裙 夏季新款")
            topk_t = gr.Slider(1, 10, value=5, step=1, label="返回条数")
            btn_t = gr.Button("检索", variant="primary")
            out_t = gr.Gallery(label="Top-k 图片", columns=5, height="auto")
            btn_t.click(t2i_search, [txt_in, topk_t], out_t)

        with gr.Tab("嵌入空间可视化"):
            gr.Markdown("把图片（蓝点）与文本（橙叉）嵌入投影到 2 维，"
                        "看两种模态是否相互靠近（对齐）。")
            n_sample = gr.Slider(50, 300, value=150, step=10, label="每类采样点数")
            btn_v = gr.Button("生成 t-SNE", variant="primary")
            out_v = gr.Image(type="filepath")
            btn_v.click(tsne_tab, [n_sample], out_v)

    demo.launch(server_name="127.0.0.1", server_port=args.port, inbrowser=True)


if __name__ == "__main__":
    main()
