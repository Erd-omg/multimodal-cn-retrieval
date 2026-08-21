"""Chinese-CLIP 对比学习微调脚本。

原理一句话：把每对（图片, 中文描述）看作正样本，其余同 batch 的都是负样本，
用 InfoNCE（对称交叉熵）拉近正样本对、推远负样本对，让图文编码进同一向量空间。

用法：
    # 微调（12~16GB 显存推荐：batch 32 + fp16；8GB 建议 batch 16 或加 --freeze vision）
    python train.py --train_csv data/annotations/train.csv \
                    --val_csv data/annotations/val.csv \
                    --output_dir output/finetuned

    # 显存紧张 / 数据少时：冻结图像塔，只微调文本塔
    python train.py --train_csv data/annotations/train.csv \
                    --val_csv data/annotations/val.csv \
                    --output_dir output/finetuned_freeze \
                    --freeze vision --batch_size 16

    # LoRA 参数高效微调（双塔同时加低秩适配器，~1M 可训参数）
    python train.py --train_csv data/annotations/train.csv \
                    --val_csv data/annotations/val.csv \
                    --output_dir output/lora \
                    --lora --batch_size 4 --epochs 1

训练完成后，模型和 processor 一起保存在 --output_dir，可直接给 eval.py / app.py 用。
"""
import argparse
import math
import types

import torch
from transformers import (
    ChineseCLIPModel,
    ChineseCLIPProcessor,
    Trainer,
    TrainingArguments,
)

from utils.dataset import ImageTextPairDataset, make_collator

# LoRA target modules — verified against ChineseCLIP ViT-B/16 + RoBERTa-wwm-Base
# ViT uses:  self_attn.q_proj / self_attn.v_proj
# BERT uses: attention.self.query / attention.self.value
# PEFT does substring matching, so short leaf names are sufficient and unique.
LORA_TARGET_MODULES = ["q_proj", "v_proj", "query", "value"]


class CLIPTrainer(Trainer):
    """训练损失 = ChineseCLIP 自带的对比学习损失（InfoNCE，return_loss=True）。

    损失原理：batch 里 image_i 与 text_i 是一对正样本，同一 batch 的其它样本
    都是负样本；对称交叉熵同时优化「图→文」与「文→图」两个方向，让正样本对
    在向量空间里互相靠近、负样本对互相远离。
    """

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        # return_loss=True 会让模型内部计算对称 InfoNCE 损失并放在 outputs.loss
        # 修复 PEFT + transformers 5.x 兼容性：inputs_embeds 会通过 **kwargs
        # 传播到 ChineseCLIPVisionEncoder，和显式传入的 inputs_embeds 冲突
        inputs = {k: v for k, v in inputs.items() if k != "inputs_embeds"}
        outputs = model(**inputs, return_loss=True)
        loss = outputs.loss
        return (loss, outputs) if return_outputs else loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default="OFA-Sys/chinese-clip-vit-base-patch16",
                        help="预训练模型名（默认中文 CLIP ViT-B/16）")
    parser.add_argument("--train_csv", required=True, help="训练集 CSV（image_path,text）")
    parser.add_argument("--val_csv", required=True, help="验证集 CSV")
    parser.add_argument("--output_dir", default="output/finetuned", help="微调权重保存目录")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5, help="学习率")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42, help="随机种子（复现实验用）")
    parser.add_argument("--no_fp16", action="store_true", help="关闭混合精度（默认开启，省显存）")
    parser.add_argument("--gradient_checkpointing", action="store_true",
                        help="梯度检查点：省激活显存（全量 bs=64 OOM 时用）")
    parser.add_argument("--freeze", choices=["none", "vision", "text"], default="none",
                        help="冻结图像塔/文本塔：8GB 显存或数据少时推荐 --freeze vision")
    parser.add_argument("--lora", action="store_true",
                        help="使用 LoRA 参数高效微调（双塔同时加低秩适配器，~1M 可训参数）。"
                             "与 --freeze 互斥。")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank（默认 16）")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha（默认 32）")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout（默认 0.1）")
    args = parser.parse_args()

    if args.lora and args.freeze != "none":
        parser.error("--lora 和 --freeze 互斥。LoRA 同时适配两个塔，无需额外冻结。")

    # ---------- 1. 模型与处理器 ----------
    print(">> 加载预训练模型:", args.model_id)
    model = ChineseCLIPModel.from_pretrained(args.model_id)
    processor = ChineseCLIPProcessor.from_pretrained(args.model_id)

    # ---------- 2. LoRA 适配 / 冻结指定塔 ----------
    if args.lora:
        from peft import LoraConfig, get_peft_model, TaskType

        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=LORA_TARGET_MODULES,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type=TaskType.FEATURE_EXTRACTION,
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

        # ---- 修复 transformers 5.x + PEFT 兼容性 ----
        # 新版 transformers 会在模型输入里塞入 inputs_embeds，而
        # ChineseCLIPModel.forward() 的签名不接收该字段，直接抛
        # "got an unexpected keyword argument 'inputs_embeds'"。
        # 这里对 PEFT 底层的 ChineseCLIPModel.forward 做包装，调用前剥离
        # inputs_embeds，从根源上避免它继续向下传播到 vision/text encoder。
        _original_forward = model.base_model.model.forward

        def _patched_forward(self, *args, **kwargs):
            kwargs.pop("inputs_embeds", None)
            return _original_forward(*args, **kwargs)

        model.base_model.model.forward = types.MethodType(
            _patched_forward, model.base_model.model
        )

        print(">> 已应用 LoRA：双塔 attention Q/V 投影各加低秩适配器")
    elif args.freeze == "vision":
        for p in model.vision_model.parameters():
            p.requires_grad_(False)
        print(">> 已冻结图像塔，只微调文本塔")
    elif args.freeze == "text":
        for p in model.text_model.parameters():
            p.requires_grad_(False)
        print(">> 已冻结文本塔，只微调图像塔")

    # ---------- 3. 数据集 ----------
    train_ds = ImageTextPairDataset(args.train_csv)
    val_ds = ImageTextPairDataset(args.val_csv)
    collator = make_collator(processor)
    print(f">> 训练集 {len(train_ds)} 对，验证集 {len(val_ds)} 对")

    # ---------- 4. 训练参数 ----------
    # 按总 step 的 10% 预热（下限 1 步）：小 batch 时每 epoch 步数少，
    # 若固定 warmup_steps=100（如 bs=64 每 epoch 仅 75 步）会超过总步数，
    # 导致学习率永远到不了目标值。
    total_steps = math.ceil(len(train_ds) / args.batch_size) * args.epochs
    warmup_steps = max(1, total_steps // 10)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        seed=args.seed,
        fp16=(not args.no_fp16) and torch.cuda.is_available(),
        gradient_checkpointing=args.gradient_checkpointing,
        save_strategy="epoch",
        eval_strategy="epoch",
        logging_steps=50,
        warmup_steps=warmup_steps,
        weight_decay=0.05,
        remove_unused_columns=False,      # 保留 image/text 列，collator 需要用到
        report_to=[],
    )

    trainer = CLIPTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    # ---------- 5. 开训 ----------
    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f">> 微调完成，模型与 processor 已保存到 {args.output_dir}")
    print(">> 下一步评估：python eval.py --csv data/annotations/test.csv --checkpoint "
          f"{args.output_dir}")


if __name__ == "__main__":
    main()
