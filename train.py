"""
增强版BERT文本分类训练脚本
支持保存训练历史用于可视化
"""
from __future__ import annotations
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import argparse
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd
from transformers import (
    TrainingArguments,
    Trainer,
    TrainerCallback,
    set_seed,
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from config import TrainConfig
from dataloader import prepare_data_pipeline
from model import create_model, save_model


class TrainingHistoryCallback(TrainerCallback):
    """
    自定义回调，用于记录训练过程中的指标
    """

    def __init__(self):
        self.history = {
            'epoch': [],
            'step': [],
            'train_loss': [],
            'eval_loss': [],
            'eval_accuracy': [],
            'eval_f1': [],
            'eval_precision': [],
            'eval_recall': [],
            'learning_rate': [],
        }
        self.current_epoch = 0

    def on_epoch_end(self, args, state, control, **kwargs):
        self.current_epoch = state.epoch

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return

        # 记录训练loss
        if 'loss' in logs:
            self.history['train_loss'].append(logs.get('loss'))
            self.history['step'].append(state.global_step)
            self.history['learning_rate'].append(logs.get('learning_rate', 0))

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is None:
            return

        self.history['epoch'].append(state.epoch)
        self.history['eval_loss'].append(metrics.get('eval_loss', 0))
        self.history['eval_accuracy'].append(metrics.get('eval_accuracy', 0))
        self.history['eval_f1'].append(metrics.get('eval_f1', 0))
        self.history['eval_precision'].append(metrics.get('eval_precision', 0))
        self.history['eval_recall'].append(metrics.get('eval_recall', 0))

    def get_history_df(self) -> pd.DataFrame:
        """获取训练历史DataFrame（按epoch）"""
        # 只取每个epoch的数据
        n_epochs = len(self.history['epoch'])

        # 计算每个epoch的平均训练loss
        if self.history['train_loss']:
            steps_per_epoch = len(self.history['train_loss']) // max(n_epochs, 1)
            epoch_train_loss = []
            for i in range(n_epochs):
                start_idx = i * steps_per_epoch
                end_idx = (i + 1) * steps_per_epoch
                epoch_losses = self.history['train_loss'][start_idx:end_idx]
                if epoch_losses:
                    epoch_train_loss.append(np.mean(epoch_losses))
                else:
                    epoch_train_loss.append(0)
        else:
            epoch_train_loss = [0] * n_epochs

        return pd.DataFrame({
            'epoch': self.history['epoch'],
            'train_loss': epoch_train_loss[:n_epochs],
            'eval_loss': self.history['eval_loss'],
            'eval_accuracy': self.history['eval_accuracy'],
            'eval_f1': self.history['eval_f1'],
            'eval_precision': self.history['eval_precision'],
            'eval_recall': self.history['eval_recall'],
        })


def parse_args() -> TrainConfig:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="BERT文本分类训练脚本（增强版）")

    # 数据参数
    parser.add_argument("--data_path", type=str,
                        default=r"E:\My struggle\Bert\online_shopping_10_cats.csv",
                        help="数据文件路径")
    parser.add_argument("--text_column", type=str, default=None,
                        help="文本列名")
    parser.add_argument("--label_column", type=str, default=None,
                        help="标签列名")
    parser.add_argument("--output_dir", type=str, default="outputs",
                        help="模型输出目录")

    # 模型参数
    parser.add_argument("--model_name", type=str, default="bert-base-chinese",
                        help="预训练模型名称")
    parser.add_argument("--max_length", type=int, default=128,
                        help="最大序列长度")

    # 训练参数
    parser.add_argument("--train_batch_size", type=int, default=16,
                        help="训练批次大小")
    parser.add_argument("--eval_batch_size", type=int, default=16,
                        help="评估批次大小")
    parser.add_argument("--learning_rate", type=float, default=2e-5,
                        help="学习率")
    parser.add_argument("--num_train_epochs", type=int, default=3,
                        help="训练轮数")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="权重衰减")
    parser.add_argument("--warmup_ratio", type=float, default=0.06,
                        help="预热比例")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子")
    parser.add_argument("--fp16", action="store_true",
                        help="是否使用混合精度训练")

    args = parser.parse_args()

    cfg = TrainConfig(
        data_path=args.data_path,
        text_column=args.text_column,
        label_column=args.label_column,
        output_dir=args.output_dir,
        model_name=args.model_name,
        max_length=args.max_length,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        seed=args.seed,
        fp16=args.fp16,
    )
    return cfg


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


def save_training_history(history_df: pd.DataFrame, output_dir: str):
    """保存训练历史"""
    history_path = os.path.join(output_dir, "training_history.csv")
    history_df.to_csv(history_path, index=False)
    print(f"✓ 训练历史已保存至: {history_path}")
    return history_path


def save_test_results(metrics: Dict, predictions: np.ndarray, labels: np.ndarray,
                      id_to_label: Dict, output_dir: str):
    """保存测试结果"""
    # 保存测试指标
    metrics_path = os.path.join(output_dir, "test_metrics.json")
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"✓ 测试指标已保存至: {metrics_path}")

    # 保存预测结果
    pred_labels = [id_to_label[p] for p in predictions]
    true_labels = [id_to_label[l] for l in labels]

    pred_df = pd.DataFrame({
        'true_label': true_labels,
        'predicted_label': pred_labels,
        'correct': [t == p for t, p in zip(true_labels, pred_labels)]
    })
    pred_path = os.path.join(output_dir, "test_predictions.csv")
    pred_df.to_csv(pred_path, index=False)
    print(f"✓ 预测结果已保存至: {pred_path}")

    return metrics_path, pred_path


def main():
    """主训练流程"""
    # 1. 解析参数
    cfg = parse_args()
    set_seed(cfg.seed)

    print("\n" + "=" * 60)
    print("开始训练流程（增强版）")
    print("=" * 60)
    print(f"模型: {cfg.model_name}")
    print(f"数据: {cfg.data_path}")
    print(f"输出: {cfg.output_dir}")
    print("=" * 60 + "\n")

    # 2. 准备数据
    tokenized_ds, tokenizer, label_to_id, id_to_label = prepare_data_pipeline(cfg)

    # 3. 创建模型
    print("\n" + "=" * 60)
    print("初始化模型")
    print("=" * 60)
    model = create_model(cfg, label_to_id)

    # 4. 创建训练历史回调
    history_callback = TrainingHistoryCallback()

    # 5. 设置训练参数
    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.train_batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        num_train_epochs=cfg.num_train_epochs,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        lr_scheduler_type="linear",
        report_to=["none"],
        fp16=cfg.fp16,
        dataloader_num_workers=0,
    )

    # 6. 创建Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["validation"],
        tokenizer=tokenizer,
        compute_metrics=build_compute_metrics(),
        callbacks=[history_callback],
    )

    # 7. 开始训练
    print("\n" + "=" * 60)
    print("开始训练")
    print("=" * 60 + "\n")
    trainer.train()

    # 8. 保存训练历史
    history_df = history_callback.get_history_df()
    save_training_history(history_df, cfg.output_dir)

    # 9. 在测试集上评估
    print("\n" + "=" * 60)
    print("测试集评估")
    print("=" * 60)

    # 获取预测结果
    test_output = trainer.predict(tokenized_ds["test"])
    predictions = np.argmax(test_output.predictions, axis=-1)
    labels = test_output.label_ids

    test_metrics = {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="macro"),
        "precision": precision_score(labels, predictions, average="macro"),
        "recall": recall_score(labels, predictions, average="macro"),
    }

    print("\n测试集指标:")
    for key, value in test_metrics.items():
        print(f"  {key}: {value:.4f}")

    # 10. 保存测试结果
    save_test_results(test_metrics, predictions, labels, id_to_label, cfg.output_dir)

    # 11. 保存模型
    print("\n" + "=" * 60)
    print("保存模型")
    print("=" * 60)
    save_model(model, tokenizer, cfg.output_dir)

    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)
    print("\n生成的文件:")
    print(f"  - 模型: {cfg.output_dir}/")
    print(f"  - 训练历史: {cfg.output_dir}/training_history.csv")
    print(f"  - 测试指标: {cfg.output_dir}/test_metrics.json")
    print(f"  - 预测结果: {cfg.output_dir}/test_predictions.csv")
    print("\n可使用 visualize.py 生成可视化图表")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()