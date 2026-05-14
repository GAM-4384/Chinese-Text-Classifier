from __future__ import annotations

import argparse
import os
from typing import List

import torch

from model import load_model_for_inference
from dataprocess import load_label_mapping


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="BERT文本分类预测脚本")
    parser.add_argument(
        "--model_dir",
        type=str,
        default="outputs",
        help="训练好的模型目录"
    )
    parser.add_argument(
        "--texts",
        type=str,
        nargs="+",
        required=True,
        help="要分类的文本（可以输入多个）"
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help="最大序列长度"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="批处理大小"
    )
    return parser.parse_args()


@torch.no_grad()
def predict_texts(
        texts: List[str],
        model,
        tokenizer,
        id_to_label: dict,
        max_length: int = 128,
        batch_size: int = 32
) -> List[tuple]:
    """
    批量预测文本分类

    Returns:
        List[tuple]: [(文本, 预测标签, 置信度), ...]
    """
    results = []

    # 分批处理
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]

        # 分词
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )

        # 预测
        outputs = model(**inputs)
        logits = outputs.logits

        # 获取预测结果和置信度
        probs = torch.softmax(logits, dim=-1)
        confidences, preds = torch.max(probs, dim=-1)

        # 转换为标签
        for text, pred, conf in zip(batch_texts, preds.tolist(), confidences.tolist()):
            label = id_to_label[pred]
            results.append((text, label, conf))

    return results


def main():
    """主预测流程"""
    args = parse_args()

    print("=" * 60)
    print("开始预测")
    print("=" * 60)

    # 1. 加载标签映射
    label_mapping_path = os.path.join(args.model_dir, "label_to_id.json")
    if not os.path.exists(label_mapping_path):
        raise FileNotFoundError(f"标签映射文件不存在: {label_mapping_path}")

    label_to_id, id_to_label = load_label_mapping(label_mapping_path)
    print(f"✓ 标签映射加载成功，共 {len(id_to_label)} 个类别")

    # 2. 加载模型
    model, tokenizer = load_model_for_inference(args.model_dir)

    # 3. 执行预测
    print(f"\n✓ 开始预测 {len(args.texts)} 条文本...")
    results = predict_texts(
        args.texts,
        model,
        tokenizer,
        id_to_label,
        max_length=args.max_length,
        batch_size=args.batch_size
    )

    # 4. 输出结果
    print("\n" + "=" * 60)
    print("预测结果")
    print("=" * 60)
    for text, label, confidence in results:
        print(f"\n文本: {text}")
        print(f"类别: {label}")
        print(f"置信度: {confidence:.4f}")
        print("-" * 60)

    print("\n" + "=" * 60)
    print("预测完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()