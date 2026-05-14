from __future__ import annotations

from typing import Dict

from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import TrainConfig


def create_model(cfg: TrainConfig, label_to_id: Dict[str, int]):
    """创建分类模型"""
    num_labels = len(label_to_id)

    # 创建id2label和label2id映射（确保JSON可序列化：id为Python int，label为str）
    id2label = {int(v): str(k) for k, v in label_to_id.items()}
    label2id = {str(k): int(v) for k, v in label_to_id.items()}

    print(f"✓ 加载预训练模型: {cfg.model_name}")
    print(f"✓ 分类数量: {num_labels}")

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )

    return model


def load_model_for_inference(model_dir: str):
    """加载训练好的模型用于推理"""
    print(f"✓ 从 {model_dir} 加载模型...")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    print("✓ 模型加载完成")
    return model, tokenizer


def save_model(model, tokenizer, output_dir: str):
    """保存模型和分词器"""
    print(f"✓ 保存模型到: {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("✓ 模型保存完成")