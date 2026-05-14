

import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import torch
from typing import List, Dict, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# 设置页面配置
st.set_page_config(
    page_title="BERT文本分类系统",
    page_icon="🤖",
    layout="wide"
)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


@st.cache_resource
def load_model(model_dir: str):
    """加载模型（带缓存）"""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    # 加载标签映射
    label_path = os.path.join(model_dir, "label_to_id.json")
    if os.path.exists(label_path):
        with open(label_path, 'r', encoding='utf-8') as f:
            label_to_id = json.load(f)
        id_to_label = {int(v): str(k) for k, v in label_to_id.items()}
    else:
        # 从模型配置中获取
        id_to_label = model.config.id2label

    return model, tokenizer, id_to_label


@torch.no_grad()
def predict_single(text: str, model, tokenizer, id_to_label: Dict) -> tuple:
    """单条文本预测"""
    inputs = tokenizer(
        text,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=-1)
    confidence, pred = torch.max(probs, dim=-1)

    label = id_to_label[pred.item()]
    all_probs = {id_to_label[i]: p.item() for i, p in enumerate(probs[0])}

    return label, confidence.item(), all_probs


@torch.no_grad()
def predict_batch(texts: List[str], model, tokenizer, id_to_label: Dict) -> List[tuple]:
    """批量预测"""
    results = []

    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=-1)
    confidences, preds = torch.max(probs, dim=-1)

    for i, (text, pred, conf) in enumerate(zip(texts, preds.tolist(), confidences.tolist())):
        label = id_to_label[pred]
        results.append((text, label, conf))

    return results


def plot_probability_bar(probs: Dict, predicted_label: str):
    """绘制概率分布柱状图"""
    fig, ax = plt.subplots(figsize=(10, 4))

    labels = list(probs.keys())
    values = list(probs.values())

    colors = ['#3498db' if l != predicted_label else '#e74c3c' for l in labels]

    bars = ax.barh(labels, values, color=colors, edgecolor='black')
    ax.set_xlim(0, 1)
    ax.set_xlabel('概率', fontsize=12)
    ax.set_title('各类别预测概率分布', fontsize=14)

    # 添加数值标签
    for bar, val in zip(bars, values):
        ax.text(val + 0.02, bar.get_y() + bar.get_height() / 2,
                f'{val:.3f}', va='center', fontsize=10)

    plt.tight_layout()
    return fig


def plot_training_history(history_df: pd.DataFrame):
    """绘制训练历史"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Loss曲线
    if 'train_loss' in history_df.columns and 'eval_loss' in history_df.columns:
        axes[0].plot(history_df['epoch'], history_df['train_loss'], 'b-o', label='训练Loss')
        axes[0].plot(history_df['epoch'], history_df['eval_loss'], 'r-s', label='验证Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Loss曲线')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

    # Accuracy曲线
    if 'eval_accuracy' in history_df.columns:
        axes[1].plot(history_df['epoch'], history_df['eval_accuracy'], 'g-^', linewidth=2)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('准确率变化')
        axes[1].grid(True, alpha=0.3)
        axes[1].set_ylim(0, 1)

    # F1曲线
    if 'eval_f1' in history_df.columns:
        axes[2].plot(history_df['epoch'], history_df['eval_f1'], 'm-d', linewidth=2)
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('F1 Score')
        axes[2].set_title('F1分数变化')
        axes[2].grid(True, alpha=0.3)
        axes[2].set_ylim(0, 1)

    plt.tight_layout()
    return fig


def plot_experiment_comparison(results: Dict):
    """绘制实验对比图"""
    models = list(results.keys())

    accuracy = [results[m].get('accuracy', 0) for m in models]
    f1 = [results[m].get('f1', 0) for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6', '#f39c12']

    # Accuracy对比
    bars1 = axes[0].bar(models, accuracy, color=colors[:len(models)], edgecolor='black')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('模型准确率对比')
    axes[0].set_ylim(0, 1)
    for bar, val in zip(bars1, accuracy):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                     f'{val:.4f}', ha='center', fontsize=10)

    # F1对比
    bars2 = axes[1].bar(models, f1, color=colors[:len(models)], edgecolor='black')
    axes[1].set_ylabel('F1 Score')
    axes[1].set_title('模型F1分数对比')
    axes[1].set_ylim(0, 1)
    for bar, val in zip(bars2, f1):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                     f'{val:.4f}', ha='center', fontsize=10)

    plt.tight_layout()
    return fig


def plot_confusion_matrix_fig(y_true, y_pred, labels):
    """绘制混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel('预测标签')
    ax.set_ylabel('真实标签')
    ax.set_title('混淆矩阵')

    plt.tight_layout()
    return fig


# ==================== Streamlit 主界面 ====================

def main():
    st.title("🤖 BERT文本分类系统")
    st.markdown("---")

    # 侧边栏
    st.sidebar.title("⚙️ 设置")

    page = st.sidebar.selectbox(
        "选择功能",
        ["📝 文本分类预测", "📊 训练结果可视化", "🔬 实验对比分析", "📁 批量预测"]
    )

    # ==================== 文本分类预测 ====================
    if page == "📝 文本分类预测":
        st.header("文本分类预测")

        # 模型选择
        model_dir = st.sidebar.text_input("模型目录", value="outputs")

        if st.sidebar.button("加载模型"):
            try:
                with st.spinner("加载模型中..."):
                    model, tokenizer, id_to_label = load_model(model_dir)
                st.sidebar.success("✅ 模型加载成功！")
                st.session_state['model'] = model
                st.session_state['tokenizer'] = tokenizer
                st.session_state['id_to_label'] = id_to_label
            except Exception as e:
                st.sidebar.error(f"❌ 模型加载失败: {e}")

        # 文本输入
        text_input = st.text_area(
            "请输入要分类的文本",
            height=100,
            placeholder="在这里输入文本..."
        )

        col1, col2 = st.columns([1, 4])
        with col1:
            predict_btn = st.button("🚀 预测", type="primary")

        if predict_btn and text_input:
            if 'model' in st.session_state:
                with st.spinner("预测中..."):
                    label, confidence, probs = predict_single(
                        text_input,
                        st.session_state['model'],
                        st.session_state['tokenizer'],
                        st.session_state['id_to_label']
                    )

                # 显示结果
                st.markdown("### 预测结果")

                col1, col2 = st.columns(2)
                with col1:
                    st.metric("预测类别", label)
                with col2:
                    st.metric("置信度", f"{confidence:.2%}")

                # 概率分布图
                st.markdown("### 概率分布")
                fig = plot_probability_bar(probs, label)
                st.pyplot(fig)

                # 详细概率表格
                with st.expander("查看详细概率"):
                    prob_df = pd.DataFrame([
                        {"类别": k, "概率": f"{v:.4f}"}
                        for k, v in sorted(probs.items(), key=lambda x: x[1], reverse=True)
                    ])
                    st.table(prob_df)
            else:
                st.warning("⚠️ 请先在侧边栏加载模型")

    # ==================== 训练结果可视化 ====================
    elif page == "📊 训练结果可视化":
        st.header("训练结果可视化")

        # 选择训练历史文件
        history_file = st.file_uploader(
            "上传训练历史文件 (training_history.csv)",
            type=['csv']
        )

        if history_file:
            history_df = pd.read_csv(history_file)

            st.markdown("### 训练历史数据")
            st.dataframe(history_df)

            st.markdown("### 训练曲线")
            fig = plot_training_history(history_df)
            st.pyplot(fig)

            # 显示最终指标
            if len(history_df) > 0:
                st.markdown("### 最终指标")
                final_row = history_df.iloc[-1]

                cols = st.columns(4)
                metrics = ['eval_accuracy', 'eval_f1', 'eval_precision', 'eval_recall']
                names = ['准确率', 'F1分数', '精确率', '召回率']

                for col, metric, name in zip(cols, metrics, names):
                    if metric in final_row:
                        col.metric(name, f"{final_row[metric]:.4f}")

        # 测试预测结果
        st.markdown("---")
        pred_file = st.file_uploader(
            "上传测试预测结果 (test_predictions.csv)",
            type=['csv']
        )

        if pred_file:
            pred_df = pd.read_csv(pred_file)

            st.markdown("### 预测结果分布")

            col1, col2 = st.columns(2)

            with col1:
                # 正确率统计
                correct_rate = pred_df['correct'].mean()
                st.metric("整体正确率", f"{correct_rate:.2%}")

            with col2:
                # 错误样本数
                error_count = (~pred_df['correct']).sum()
                st.metric("错误样本数", error_count)

            # 混淆矩阵
            st.markdown("### 混淆矩阵")
            labels = sorted(pred_df['true_label'].unique())
            fig = plot_confusion_matrix_fig(
                pred_df['true_label'],
                pred_df['predicted_label'],
                labels
            )
            st.pyplot(fig)

            # 错误样本分析
            with st.expander("查看错误样本"):
                error_df = pred_df[~pred_df['correct']]
                st.dataframe(error_df)

    # ==================== 实验对比分析 ====================
    elif page == "🔬 实验对比分析":
        st.header("实验对比分析")

        # 上传实验结果
        results_file = st.file_uploader(
            "上传实验结果文件 (experiment_results.json)",
            type=['json']
        )

        if results_file:
            results = json.load(results_file)

            st.markdown("### 实验结果概览")

            # 转换为表格
            results_df = pd.DataFrame(results).T
            st.dataframe(results_df)

            # 对比图
            st.markdown("### 性能对比图")
            fig = plot_experiment_comparison(results)
            st.pyplot(fig)

            # 找出最佳模型
            st.markdown("### 结论")

            valid_results = {k: v for k, v in results.items() if 'error' not in v}

            if valid_results:
                best_acc = max(valid_results.keys(), key=lambda x: valid_results[x].get('accuracy', 0))
                best_f1 = max(valid_results.keys(), key=lambda x: valid_results[x].get('f1', 0))

                col1, col2 = st.columns(2)
                with col1:
                    st.success(f"🏆 最佳准确率模型: **{best_acc}**")
                    st.write(f"Accuracy: {valid_results[best_acc]['accuracy']:.4f}")
                with col2:
                    st.success(f"🏆 最佳F1模型: **{best_f1}**")
                    st.write(f"F1: {valid_results[best_f1]['f1']:.4f}")
        else:
            # 提供手动输入选项
            st.markdown("### 或者手动输入实验结果")

            num_models = st.number_input("模型数量", min_value=2, max_value=5, value=2)

            results = {}
            for i in range(num_models):
                st.markdown(f"**模型 {i + 1}**")
                col1, col2, col3 = st.columns(3)

                with col1:
                    name = st.text_input(f"名称_{i}", value=f"Model_{i + 1}")
                with col2:
                    acc = st.number_input(f"Accuracy_{i}", min_value=0.0, max_value=1.0, value=0.85)
                with col3:
                    f1 = st.number_input(f"F1_{i}", min_value=0.0, max_value=1.0, value=0.83)

                results[name] = {"accuracy": acc, "f1": f1}

            if st.button("生成对比图"):
                fig = plot_experiment_comparison(results)
                st.pyplot(fig)

    # ==================== 批量预测 ====================
    elif page == "📁 批量预测":
        st.header("批量预测")

        model_dir = st.sidebar.text_input("模型目录", value="outputs", key="batch_model_dir")

        if st.sidebar.button("加载模型", key="batch_load"):
            try:
                with st.spinner("加载模型中..."):
                    model, tokenizer, id_to_label = load_model(model_dir)
                st.sidebar.success("✅ 模型加载成功！")
                st.session_state['batch_model'] = model
                st.session_state['batch_tokenizer'] = tokenizer
                st.session_state['batch_id_to_label'] = id_to_label
            except Exception as e:
                st.sidebar.error(f"❌ 模型加载失败: {e}")

        # 上传文件
        uploaded_file = st.file_uploader(
            "上传CSV文件（需包含text列）",
            type=['csv']
        )

        if uploaded_file and 'batch_model' in st.session_state:
            df = pd.read_csv(uploaded_file)

            # 选择文本列
            text_col = st.selectbox("选择文本列", df.columns)

            if st.button("🚀 开始批量预测"):
                texts = df[text_col].astype(str).tolist()

                with st.spinner(f"预测中... (共{len(texts)}条)"):
                    results = predict_batch(
                        texts,
                        st.session_state['batch_model'],
                        st.session_state['batch_tokenizer'],
                        st.session_state['batch_id_to_label']
                    )

                # 添加预测结果
                df['预测类别'] = [r[1] for r in results]
                df['置信度'] = [r[2] for r in results]

                st.success("✅ 预测完成！")

                # 显示结果
                st.dataframe(df)

                # 下载按钮
                csv = df.to_csv(index=False).encode('utf-8-sig')
                st.download_button(
                    label="📥 下载结果",
                    data=csv,
                    file_name="prediction_results.csv",
                    mime="text/csv"
                )

                # 统计信息
                st.markdown("### 预测统计")
                label_counts = df['预测类别'].value_counts()

                fig, ax = plt.subplots(figsize=(10, 5))
                label_counts.plot(kind='bar', ax=ax, color='#3498db', edgecolor='black')
                ax.set_xlabel('类别')
                ax.set_ylabel('数量')
                ax.set_title('各类别预测数量分布')
                plt.xticks(rotation=45, ha='right')
                plt.tight_layout()
                st.pyplot(fig)


if __name__ == "__main__":
    main()