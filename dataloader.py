from __future__ import annotations

from typing import Dict

import pandas as pd
from datasets import Dataset, DatasetDict, ClassLabel
from transformers import AutoTokenizer

from config import TrainConfig


def create_hf_datasets(
        train_df: pd.DataFrame,
        valid_df: pd.DataFrame,
        test_df: pd.DataFrame,
        text_col: str,
        label_col: str,
        label_to_id: Dict[str, int],
) -> DatasetDict:
    """将pandas DataFrame转换为HuggingFace Dataset格式"""

    def map_label(v):
        return label_to_id[v]

    # 创建Dataset对象
    train = Dataset.from_pandas(
        pd.DataFrame({
            "text": train_df[text_col].astype(str).fillna(""),
            "label": train_df[label_col].map(map_label)
        })
    )
    valid = Dataset.from_pandas(
        pd.DataFrame({
            "text": valid_df[text_col].astype(str).fillna(""),
            "label": valid_df[label_col].map(map_label)
        })
    )
    test = Dataset.from_pandas(
        pd.DataFrame({
            "text": test_df[text_col].astype(str).fillna(""),
            "label": test_df[label_col].map(map_label)
        })
    )

    # 设置标签特征（names 需为 Python 字符串，避免 numpy.int64 导致 JSON 序列化错误）
    features = train.features.copy()
    features["label"] = ClassLabel(
        num_classes=len(label_to_id),
        names=[str(k) for k, _ in sorted(label_to_id.items(), key=lambda x: x[1])]
    )

    train = train.cast(features)
    valid = valid.cast(features)
    test = test.cast(features)

    print("[OK] HuggingFace Dataset创建成功")

    return DatasetDict(train=train, validation=valid, test=test)


def tokenize_dataset(cfg: TrainConfig, ds: DatasetDict):
    """对数据集进行分词处理"""
    print(f"[OK] 加载分词器: {cfg.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True)

    def tokenize_function(batch):
        texts = batch["text"]
        # 保证传给分词器的是字符串列表
        if not isinstance(texts, list):
            texts = list(texts)
        texts = ["" if x is None else str(x) for x in texts]
        return tokenizer(
            texts,
            padding=False,
            truncation=True,
            max_length=cfg.max_length
        )

    print("[OK] 开始分词处理...")
    tokenized_ds = ds.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"],
        desc="Tokenizing"
    )

    print("[OK] 分词处理完成")
    return tokenized_ds, tokenizer


def prepare_data_pipeline(cfg: TrainConfig):
    """完整的数据准备流水线"""
    from dataprocess import (
        load_dataframe,
        build_label_mapping,
        split_dataset,
        save_label_mapping,
        ensure_dir
    )
    import os

    print("=" * 60)
    print("开始数据准备流程")
    print("=" * 60)

    # 1. 加载数据
    df, text_col, label_col = load_dataframe(
        cfg.data_path,
        cfg.text_column,
        cfg.label_column
    )

    # 2. 划分数据集
    train_df, valid_df, test_df = split_dataset(
        df, text_col, label_col,
        test_size=cfg.test_size,
        valid_size=cfg.valid_size,
        seed=cfg.seed
    )

    # 3. 构建标签映射
    label_to_id, id_to_label = build_label_mapping(train_df[label_col])

    # 4. 保存标签映射
    ensure_dir(cfg.output_dir)
    save_label_mapping(label_to_id, os.path.join(cfg.output_dir, "label_to_id.json"))

    # 5. 创建HuggingFace Dataset
    ds = create_hf_datasets(
        train_df, valid_df, test_df,
        text_col, label_col, label_to_id
    )

    # 6. 分词处理
    tokenized_ds, tokenizer = tokenize_dataset(cfg, ds)

    print("=" * 60)
    print("数据准备完成!")
    print("=" * 60)

    return tokenized_ds, tokenizer, label_to_id, id_to_label