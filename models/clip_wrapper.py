"""Chinese-CLIP 模型的加载与推理封装。

对外只暴露两个能力：
1. load_model_and_processor() —— 加载预训练 / 微调后的模型。
2. 各脚本通过该函数拿到 model / processor / device 后，自行调用
   get_image_features() / get_text_features() 计算嵌入向量。

支持的 checkpoint 格式：
  - 全量微调：标准 HuggingFace 模型目录（含 config.json）
  - LoRA 适配器：PEFT adapter 目录（含 adapter_config.json）
    → 自动检测、加载并 merge_and_unload，推理时表现为普通 ChineseCLIPModel
"""
import os
from typing import Optional

import torch
from transformers import ChineseCLIPModel, ChineseCLIPProcessor

# 官方在 HuggingFace 上发布的预训练权重（中文图文对比预训练）
MODEL_ID = "OFA-Sys/chinese-clip-vit-base-patch16"


def _is_lora_checkpoint(checkpoint_dir: str) -> bool:
    """检测目录是否为 PEFT LoRA adapter checkpoint。"""
    return os.path.isfile(os.path.join(checkpoint_dir, "adapter_config.json"))


def load_model_and_processor(
    model_id: str = MODEL_ID,
    checkpoint: Optional[str] = None,
    device: Optional[str] = None,
):
    """加载模型与处理器。

    Args:
        model_id: HuggingFace 预训练模型名。
        checkpoint: 微调后权重所在目录（由 train.py 保存）。
                    传了就加载微调权重，不传则用预训练权重（零样本）。
        device: "cuda" / "cpu"，默认自动选择。
    Returns:
        (model, processor, device)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = ChineseCLIPProcessor.from_pretrained(model_id)
    if checkpoint is not None:
        if _is_lora_checkpoint(checkpoint):
            # LoRA adapter：加载基座 → 挂载 adapter → 合并权重到基座
            print(f">> 检测到 LoRA checkpoint: {checkpoint}")
            from peft import PeftModel

            base_model = ChineseCLIPModel.from_pretrained(model_id)
            model = PeftModel.from_pretrained(base_model, checkpoint)
            model = model.merge_and_unload()  # 合并后返回纯 ChineseCLIPModel
            print(">> LoRA 权重已合并到基座模型")
        else:
            # 全量微调 checkpoint（train.py 保存的完整权重）
            model = ChineseCLIPModel.from_pretrained(checkpoint)
    else:
        model = ChineseCLIPModel.from_pretrained(model_id)

    model.to(device)
    model.eval()
    return model, processor, device
