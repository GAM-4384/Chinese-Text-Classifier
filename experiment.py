"""
BERT文本分类对照实验模块
支持多个模型的对比实验
"""

from __future__ import annotations
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import argparse
import json
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from config import TrainConfig
from dataloader import prepare_data_pipeline
from visualize import (
    plot_experiment_comparison,
    plot_comprehensive_comparison,
    generate_report,
)


@dataclass
class ExperimentConfig:
    """实验配置"""
    # 要对比的模型列表
    models: List[str] = field(default_factory=lambda: [
        "bert-base-chinese",
        "hfl/chinese-roberta-wwm-ext",
        "hfl/chinese-bert-wwm-ext",
    ])

    # 数据配置
    data_path: str = r"E:\My struggle\Bert\online_shopping_10_cats.csv"
    text_column: Optional[str] = None
    label_column: Optional[str] = None

    # 训练配置（所有模型使用相同配置以保证公平对比）
    max_length: int = 128
    train_batch_size: int = 16
    eval_batch_size: int = 16
    learning_rate: float = 2e-5
    num_train_epochs: int = 3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    seed: int = 42
    fp16: bool = True

    # 输出配置
    output_dir: str = "experiment_outputs"


def create_train_config_for_model(exp_cfg: ExperimentConfig, model_name: str) -> TrainConfig:
    """为特定模型创建训练配置"""
    # 为每个模型创建独立的输出目录
    model_short_name = model_name.split("/")[-1]
    output_dir = os.path.join(exp_cfg.output_dir, model_short_name)

    return TrainConfig(
        data_path=exp_cfg.data_path,
        text_column=exp_cfg.text_column,
        label_column=exp_cfg.label_column,
        output_dir=output_dir,
        model_name=model_name,
        max_length=exp_cfg.max_length,
        train_batch_size=exp_cfg.train_batch_size,
        eval_batch_size=exp_cfg.eval_batch_size,
        learning_rate=exp_cfg.learning_rate,
        num_train_epochs=exp_cfg.num_train_epochs,
        weight_decay=exp_cfg.weight_decay,
        warmup_ratio=exp_cfg.warmup_ratio,
        seed=exp_cfg.seed,
        fp16=exp_cfg.fp16,
    )


def build_compute_metrics():
    """构建评估指标计算函数"""

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)

        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average="macro")
        precision = precision_score(labels, preds, average="macro")
        recall = recall_score(labels, preds, average="macro")

        return {
            "accuracy": acc,
            "f1": f1,
            "precision": precision,
            "recall": recall
        }

    return compute_metrics


def train_single_model(
        model_name: str,
        tokenized_ds,
        label_to_id: Dict[str, int],
        cfg: TrainConfig
) -> Dict:
    """
    训练单个模型并返回结果

    Returns:
        包含训练结果的字典
    """
    print("\n" + "=" * 60)
    print(f"开始训练模型: {model_name}")
    print("=" * 60)

    # 记录开始时间
    start_time = time.time()

    # 创建模型
    num_labels = len(label_to_id)
    id2label = {int(v): str(k) for k, v in label_to_id.items()}
    label2id = {str(k): int(v) for k, v in label_to_id.items()}

    print(f"✓ 加载预训练模型: {model_name}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
        )
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        return {"error": str(e)}

    # 设置训练参数
    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.train_batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        num_train_epochs=cfg.num_train_epochs,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to=["none"],
        fp16=cfg.fp16,
        dataloader_num_workers=0,
    )

    # 创建Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["validation"],
        tokenizer=tokenizer,
        compute_metrics=build_compute_metrics(),
    )

    # 训练
    print("\n开始训练...")
    trainer.train()

    # 记录训练时间
    train_time = time.time() - start_time

    # 在测试集上评估
    print("\n在测试集上评估...")
    test_metrics = trainer.evaluate(tokenized_ds["test"])

    # 整理结果
    results = {
        "model_name": model_name,
        "accuracy": test_metrics.get("eval_accuracy", 0),
        "f1": test_metrics.get("eval_f1", 0),
        "precision": test_metrics.get("eval_precision", 0),
        "recall": test_metrics.get("eval_recall", 0),
        "eval_loss": test_metrics.get("eval_loss", 0),
        "train_time": train_time,
    }

    print(f"\n✓ 模型 {model_name} 训练完成!")
    print(f"  - Accuracy: {results['accuracy']:.4f}")
    print(f"  - F1: {results['f1']:.4f}")
    print(f"  - 训练时间: {train_time:.2f}秒")

    # 保存模型
    model.save_pretrained(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)

    return results


def run_experiments(exp_cfg: ExperimentConfig) -> Dict:
    """
    运行所有实验

    Returns:
        所有模型的实验结果
    """
    print("\n" + "=" * 60)
    print("开始对照实验")
    print("=" * 60)
    print(f"待测试模型: {exp_cfg.models}")
    print(f"数据集: {exp_cfg.data_path}")
    print("=" * 60)

    set_seed(exp_cfg.seed)

    # 准备数据（只需要准备一次，使用第一个模型的tokenizer）
    # 注意：不同模型可能需要不同的tokenizer，这里我们为每个模型单独tokenize

    all_results = {}

    for model_name in exp_cfg.models:
        print(f"\n{'=' * 60}")
        print(f"处理模型: {model_name}")
        print("=" * 60)

        # 为当前模型创建配置
        cfg = create_train_config_for_model(exp_cfg, model_name)

        try:
            # 准备数据（使用当前模型的tokenizer）
            tokenized_ds, tokenizer, label_to_id, id_to_label = prepare_data_pipeline(cfg)

            # 训练模型
            results = train_single_model(
                model_name,
                tokenized_ds,
                label_to_id,
                cfg
            )

            # 简化模型名称作为key
            short_name = model_name.split("/")[-1]
            all_results[short_name] = results

        except Exception as e:
            print(f"✗ 模型 {model_name} 处理失败: {e}")
            short_name = model_name.split("/")[-1]
            all_results[short_name] = {"error": str(e)}

    return all_results


def save_results(results: Dict, output_dir: str):
    """保存实验结果"""
    os.makedirs(output_dir, exist_ok=True)

    # 保存JSON格式结果
    results_path = os.path.join(output_dir, "experiment_results.json")
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"✓ 结果已保存至: {results_path}")

    return results_path


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="BERT文本分类对照实验")

    # 数据参数
    parser.add_argument("--data_path", type=str,
                        default=r"E:\My struggle\Bert\online_shopping_10_cats.csv",
                        help="数据文件路径")
    parser.add_argument("--text_column", type=str, default=None,
                        help="文本列名")
    parser.add_argument("--label_column", type=str, default=None,
                        help="标签列名")

    # 模型参数
    parser.add_argument("--models", type=str, nargs="+",
                        default=[
                            "bert-base-chinese",
                            "hfl/chinese-roberta-wwm-ext",
                            "hfl/chinese-bert-wwm-ext",
                        ],
                        help="要对比的模型列表")

    # 训练参数
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--train_batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")

    # 输出参数
    parser.add_argument("--output_dir", type=str, default="experiment_outputs",
                        help="输出目录")
    parser.add_argument("--visualize", action="store_true",
                        help="是否生成可视化图表")

    args = parser.parse_args()

    # 创建实验配置
    exp_cfg = ExperimentConfig(
        models=args.models,
        data_path=args.data_path,
        text_column=args.text_column,
        label_column=args.label_column,
        max_length=args.max_length,
        train_batch_size=args.train_batch_size,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        seed=args.seed,
        fp16=args.fp16,
        output_dir=args.output_dir,
    )

    # 运行实验
    results = run_experiments(exp_cfg)

    # 保存结果
    results_path = save_results(results, exp_cfg.output_dir)

    # 生成可视化（如果指定）
    if args.visualize:
        print("\n生成可视化图表...")
        generate_report(results, os.path.join(exp_cfg.output_dir, "visualizations"))

    # 打印总结
    print("\n" + "=" * 60)
    print("实验总结")
    print("=" * 60)

    # 过滤掉失败的实验
    valid_results = {k: v for k, v in results.items() if "error" not in v}

    if valid_results:
        # 找出最佳模型
        best_acc_model = max(valid_results.keys(),
                             key=lambda x: valid_results[x].get('accuracy', 0))
        best_f1_model = max(valid_results.keys(),
                            key=lambda x: valid_results[x].get('f1', 0))

        print(f"\n最佳准确率: {best_acc_model}")
        print(f"  Accuracy: {valid_results[best_acc_model]['accuracy']:.4f}")

        print(f"\n最佳F1分数: {best_f1_model}")
        print(f"  F1: {valid_results[best_f1_model]['f1']:.4f}")

        print("\n各模型详细结果:")
        print("-" * 60)
        for model, metrics in valid_results.items():
            print(f"\n{model}:")
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  F1: {metrics['f1']:.4f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall: {metrics['recall']:.4f}")
            print(f"  训练时间: {metrics['train_time']:.2f}秒")

    print("\n" + "=" * 60)
    print("所有实验完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()