"""
BERT文本分类可视化模块
用于展示训练过程、模型效果和实验对比
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def load_training_history(log_path: str) -> pd.DataFrame:
    """加载训练日志"""
    if not os.path.exists(log_path):
        raise FileNotFoundError(f"训练日志不存在: {log_path}")
    return pd.read_csv(log_path)


def load_experiment_results(results_path: str) -> Dict:
    """加载实验结果"""
    with open(results_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def plot_training_curves(history_df: pd.DataFrame, save_path: Optional[str] = None):
    """
    绘制训练曲线（Loss和指标变化）
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # 1. Loss曲线
    if 'train_loss' in history_df.columns:
        axes[0].plot(history_df['epoch'], history_df['train_loss'],
                     'b-o', label='训练Loss', linewidth=2, markersize=6)
    if 'eval_loss' in history_df.columns:
        axes[0].plot(history_df['epoch'], history_df['eval_loss'],
                     'r-s', label='验证Loss', linewidth=2, markersize=6)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('训练与验证Loss曲线', fontsize=14)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # 2. Accuracy曲线
    if 'eval_accuracy' in history_df.columns:
        axes[1].plot(history_df['epoch'], history_df['eval_accuracy'],
                     'g-^', label='验证Accuracy', linewidth=2, markersize=6)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Accuracy', fontsize=12)
        axes[1].set_title('验证集准确率变化', fontsize=14)
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)
        axes[1].set_ylim([0, 1])

    # 3. F1曲线
    if 'eval_f1' in history_df.columns:
        axes[2].plot(history_df['epoch'], history_df['eval_f1'],
                     'm-d', label='验证F1', linewidth=2, markersize=6)
        axes[2].set_xlabel('Epoch', fontsize=12)
        axes[2].set_ylabel('F1 Score', fontsize=12)
        axes[2].set_title('验证集F1分数变化', fontsize=14)
        axes[2].legend(fontsize=10)
        axes[2].grid(True, alpha=0.3)
        axes[2].set_ylim([0, 1])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 训练曲线已保存至: {save_path}")

    plt.show()
    return fig


def plot_confusion_matrix(y_true: List, y_pred: List, labels: List[str],
                          save_path: Optional[str] = None):
    """
    绘制混淆矩阵
    """
    cm = confusion_matrix(y_true, y_pred)

    # 计算百分比
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 1. 数量混淆矩阵
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=axes[0])
    axes[0].set_xlabel('预测标签', fontsize=12)
    axes[0].set_ylabel('真实标签', fontsize=12)
    axes[0].set_title('混淆矩阵（数量）', fontsize=14)

    # 2. 百分比混淆矩阵
    sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Greens',
                xticklabels=labels, yticklabels=labels, ax=axes[1])
    axes[1].set_xlabel('预测标签', fontsize=12)
    axes[1].set_ylabel('真实标签', fontsize=12)
    axes[1].set_title('混淆矩阵（百分比%）', fontsize=14)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 混淆矩阵已保存至: {save_path}")

    plt.show()
    return fig


def plot_class_metrics(y_true: List, y_pred: List, labels: List[str],
                       save_path: Optional[str] = None):
    """
    绘制各类别的精确率、召回率、F1分数柱状图
    """
    report = classification_report(y_true, y_pred, target_names=labels, output_dict=True)

    # 提取各类别指标
    metrics_data = []
    for label in labels:
        if label in report:
            metrics_data.append({
                '类别': label,
                'Precision': report[label]['precision'],
                'Recall': report[label]['recall'],
                'F1-Score': report[label]['f1-score']
            })

    df_metrics = pd.DataFrame(metrics_data)

    # 绘制分组柱状图
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(labels))
    width = 0.25

    bars1 = ax.bar(x - width, df_metrics['Precision'], width, label='Precision', color='#3498db')
    bars2 = ax.bar(x, df_metrics['Recall'], width, label='Recall', color='#2ecc71')
    bars3 = ax.bar(x + width, df_metrics['F1-Score'], width, label='F1-Score', color='#e74c3c')

    ax.set_xlabel('类别', fontsize=12)
    ax.set_ylabel('分数', fontsize=12)
    ax.set_title('各类别分类指标对比', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.legend(fontsize=10)
    ax.set_ylim([0, 1.1])
    ax.grid(True, alpha=0.3, axis='y')

    # 添加数值标签
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 类别指标图已保存至: {save_path}")

    plt.show()
    return fig


def plot_experiment_comparison(results: Dict, save_path: Optional[str] = None):
    """
    绘制多个实验/模型的对比图

    results格式:
    {
        "模型名称1": {"accuracy": 0.9, "f1": 0.88, "train_time": 120},
        "模型名称2": {"accuracy": 0.85, "f1": 0.83, "train_time": 80},
        ...
    }
    """
    models = list(results.keys())

    # 提取指标
    accuracy = [results[m].get('accuracy', 0) for m in models]
    f1 = [results[m].get('f1', 0) for m in models]
    train_time = [results[m].get('train_time', 0) for m in models]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6', '#f39c12']

    # 1. Accuracy对比
    bars1 = axes[0].bar(models, accuracy, color=colors[:len(models)], edgecolor='black')
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].set_title('模型准确率对比', fontsize=14)
    axes[0].set_ylim([0, 1])
    axes[0].tick_params(axis='x', rotation=45)
    for bar, val in zip(bars1, accuracy):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                     f'{val:.4f}', ha='center', fontsize=10)

    # 2. F1对比
    bars2 = axes[1].bar(models, f1, color=colors[:len(models)], edgecolor='black')
    axes[1].set_ylabel('F1 Score', fontsize=12)
    axes[1].set_title('模型F1分数对比', fontsize=14)
    axes[1].set_ylim([0, 1])
    axes[1].tick_params(axis='x', rotation=45)
    for bar, val in zip(bars2, f1):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                     f'{val:.4f}', ha='center', fontsize=10)

    # 3. 训练时间对比
    bars3 = axes[2].bar(models, train_time, color=colors[:len(models)], edgecolor='black')
    axes[2].set_ylabel('训练时间 (秒)', fontsize=12)
    axes[2].set_title('模型训练时间对比', fontsize=14)
    axes[2].tick_params(axis='x', rotation=45)
    for bar, val in zip(bars3, train_time):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + max(train_time) * 0.02,
                     f'{val:.1f}s', ha='center', fontsize=10)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 实验对比图已保存至: {save_path}")

    plt.show()
    return fig


def plot_comprehensive_comparison(results: Dict, save_path: Optional[str] = None):
    """
    绘制综合雷达图对比多个模型
    """
    models = list(results.keys())

    # 定义评估维度
    metrics = ['Accuracy', 'F1-Score', 'Precision', 'Recall']

    # 准备数据
    data = []
    for model in models:
        model_data = [
            results[model].get('accuracy', 0),
            results[model].get('f1', 0),
            results[model].get('precision', results[model].get('accuracy', 0)),
            results[model].get('recall', results[model].get('f1', 0))
        ]
        data.append(model_data)

    # 创建雷达图
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # 闭合

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6', '#f39c12']

    for i, (model, model_data) in enumerate(zip(models, data)):
        values = model_data + model_data[:1]
        ax.plot(angles, values, 'o-', linewidth=2,
                label=model, color=colors[i % len(colors)])
        ax.fill(angles, values, alpha=0.15, color=colors[i % len(colors)])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=12)
    ax.set_ylim(0, 1)
    ax.set_title('模型综合性能雷达图', fontsize=14, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
    ax.grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 综合对比雷达图已保存至: {save_path}")

    plt.show()
    return fig


def plot_prediction_confidence(predictions: List[tuple], save_path: Optional[str] = None):
    """
    绘制预测置信度分布图

    predictions: [(text, label, confidence), ...]
    """
    labels = [p[1] for p in predictions]
    confidences = [p[2] for p in predictions]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 1. 置信度分布直方图
    axes[0].hist(confidences, bins=20, color='#3498db', edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('置信度', fontsize=12)
    axes[0].set_ylabel('样本数量', fontsize=12)
    axes[0].set_title('预测置信度分布', fontsize=14)
    axes[0].axvline(x=np.mean(confidences), color='red', linestyle='--',
                    label=f'平均值: {np.mean(confidences):.3f}')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # 2. 各类别平均置信度
    label_conf = {}
    for label, conf in zip(labels, confidences):
        if label not in label_conf:
            label_conf[label] = []
        label_conf[label].append(conf)

    label_names = list(label_conf.keys())
    avg_confs = [np.mean(label_conf[l]) for l in label_names]

    bars = axes[1].bar(label_names, avg_confs, color='#2ecc71', edgecolor='black')
    axes[1].set_xlabel('类别', fontsize=12)
    axes[1].set_ylabel('平均置信度', fontsize=12)
    axes[1].set_title('各类别平均预测置信度', fontsize=14)
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].set_ylim([0, 1])
    axes[1].grid(True, alpha=0.3, axis='y')

    for bar, val in zip(bars, avg_confs):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                     f'{val:.3f}', ha='center', fontsize=9)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 置信度分布图已保存至: {save_path}")

    plt.show()
    return fig


def generate_report(results: Dict, output_dir: str):
    """
    生成完整的实验报告（包含所有可视化图表）
    """
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("生成实验报告")
    print("=" * 60)

    # 1. 绘制实验对比图
    plot_experiment_comparison(
        results,
        save_path=os.path.join(output_dir, "experiment_comparison.png")
    )

    # 2. 绘制雷达图
    plot_comprehensive_comparison(
        results,
        save_path=os.path.join(output_dir, "radar_comparison.png")
    )

    # 3. 保存结果到CSV
    df_results = pd.DataFrame(results).T
    df_results.to_csv(os.path.join(output_dir, "experiment_results.csv"))
    print(f"✓ 实验结果已保存至: {os.path.join(output_dir, 'experiment_results.csv')}")

    # 4. 生成文本报告
    report_path = os.path.join(output_dir, "experiment_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("BERT文本分类实验报告\n")
        f.write("=" * 60 + "\n\n")

        for model, metrics in results.items():
            f.write(f"\n模型: {model}\n")
            f.write("-" * 40 + "\n")
            for key, value in metrics.items():
                if isinstance(value, float):
                    f.write(f"  {key}: {value:.4f}\n")
                else:
                    f.write(f"  {key}: {value}\n")

        # 找出最佳模型
        best_acc_model = max(results.keys(), key=lambda x: results[x].get('accuracy', 0))
        best_f1_model = max(results.keys(), key=lambda x: results[x].get('f1', 0))

        f.write("\n" + "=" * 60 + "\n")
        f.write("结论\n")
        f.write("=" * 60 + "\n")
        f.write(f"最佳准确率模型: {best_acc_model} (Accuracy: {results[best_acc_model]['accuracy']:.4f})\n")
        f.write(f"最佳F1分数模型: {best_f1_model} (F1: {results[best_f1_model]['f1']:.4f})\n")

    print(f"✓ 文本报告已保存至: {report_path}")
    print("\n" + "=" * 60)
    print("报告生成完成!")
    print("=" * 60)


# ==================== 示例使用 ====================

def demo_visualization():
    """演示可视化功能"""
    print("=" * 60)
    print("可视化演示")
    print("=" * 60)

    # 模拟训练历史数据
    history_data = {
        'epoch': [1, 2, 3, 4, 5],
        'train_loss': [1.2, 0.8, 0.5, 0.3, 0.2],
        'eval_loss': [1.1, 0.75, 0.55, 0.4, 0.35],
        'eval_accuracy': [0.7, 0.8, 0.85, 0.88, 0.9],
        'eval_f1': [0.68, 0.78, 0.83, 0.86, 0.88]
    }
    history_df = pd.DataFrame(history_data)

    # 绘制训练曲线
    plot_training_curves(history_df, save_path="demo_training_curves.png")

    # 模拟实验对比数据
    experiment_results = {
        "BERT-base": {"accuracy": 0.90, "f1": 0.88, "train_time": 120, "precision": 0.89, "recall": 0.87},
        "RoBERTa": {"accuracy": 0.92, "f1": 0.91, "train_time": 130, "precision": 0.91, "recall": 0.90},
        "BERT-wwm": {"accuracy": 0.91, "f1": 0.89, "train_time": 125, "precision": 0.90, "recall": 0.88}
    }

    # 绘制对比图
    plot_experiment_comparison(experiment_results, save_path="demo_comparison.png")
    plot_comprehensive_comparison(experiment_results, save_path="demo_radar.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="可视化工具")
    parser.add_argument("--demo", action="store_true", help="运行演示")
    parser.add_argument("--results", type=str, help="实验结果JSON文件路径")
    parser.add_argument("--output", type=str, default="visualizations", help="输出目录")

    args = parser.parse_args()

    if args.demo:
        demo_visualization()
    elif args.results:
        results = load_experiment_results(args.results)
        generate_report(results, args.output)
    else:
        print("请使用 --demo 运行演示，或使用 --results 指定结果文件")