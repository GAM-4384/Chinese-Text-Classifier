from __future__ import annotations

import json
import os
from typing import Dict, Iterable, Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


def ensure_dir(path: str) -> None:
    """确保目录存在"""
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def infer_columns(
        df: pd.DataFrame,
        text_column: Optional[str],
        label_column: Optional[str]
) -> Tuple[str, str]:
    """自动推断文本列和标签列"""
    candidates_text = ["text", "review", "content", "sentence", "comment", "review_text"]
    candidates_label = ["label", "category", "cat", "target", "labels"]

    def find_col(cands: Iterable[str]) -> Optional[str]:
        lc_cols = {c.lower(): c for c in df.columns}
        for k in cands:
            if k in lc_cols:
                return lc_cols[k]
        return None

    final_text = text_column or find_col(candidates_text)
    final_label = label_column or find_col(candidates_label)

    if final_text is None or final_label is None:
        raise ValueError(
            f"Cannot infer columns. Available: {list(df.columns)}. "
            f"Specify --text_column and --label_column explicitly."
        )
    return final_text, final_label


def load_dataframe(data_path: str, text_column: Optional[str], label_column: Optional[str]) -> Tuple[
    pd.DataFrame, str, str]:
    """加载CSV数据并推断列名"""
    df = pd.read_csv(data_path, encoding='utf-8')
    text_col, label_col = infer_columns(df, text_column, label_column)
    print(f"[OK] 数据加载成功: {len(df)} 条记录")
    print(f"[OK] 文本列: {text_col}, 标签列: {label_col}")
    return df, text_col, label_col


def build_label_mapping(series: pd.Series) -> Tuple[Dict[str, int], Dict[int, str]]:
    """构建标签到ID的映射"""
    classes = sorted(series.unique())
    label_to_id = {c: i for i, c in enumerate(classes)}
    id_to_label = {i: c for c, i in label_to_id.items()}
    print(f"[OK] 标签数量: {len(classes)}")
    print(f"[OK] 标签列表: {classes}")
    return label_to_id, id_to_label


def split_dataset(
        df: pd.DataFrame,
        text_col: str,
        label_col: str,
        test_size: float = 0.2,
        valid_size: float = 0.5,
        seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """划分训练集、验证集、测试集"""
    # 首先划分训练集和临时集
    train_df, tmp_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df[label_col]
    )

    # 将临时集划分为验证集和测试集
    valid_df, test_df = train_test_split(
        tmp_df,
        test_size=valid_size,
        random_state=seed,
        stratify=tmp_df[label_col]
    )

    train_df = train_df.reset_index(drop=True)
    valid_df = valid_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print(f"[OK] 数据集划分完成:")
    print(f"  - 训练集: {len(train_df)} 条")
    print(f"  - 验证集: {len(valid_df)} 条")
    print(f"  - 测试集: {len(test_df)} 条")

    return train_df, valid_df, test_df


def save_label_mapping(label_to_id, filepath):
    """保存标签到ID映射到JSON，确保可序列化且通用
    - JSON键必须为字符串，因此统一将label转为str
    - ID统一转为Python int
    """
    label_to_id_serializable = {str(k): int(v) for k, v in label_to_id.items()}
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(label_to_id_serializable, f, ensure_ascii=False, indent=2)

def load_label_mapping(path: str) -> Tuple[Dict[str, int], Dict[int, str]]:
    """从JSON文件加载标签映射"""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    # 存储时label为str，这里解析回：label_to_id[label(str)] = int(id)
    label_to_id = {str(k): int(v) for k, v in raw.items()}
    # 同时提供 id_to_label[int(id)] = label(str)
    id_to_label = {int(v): str(k) for k, v in label_to_id.items()}
    return label_to_id, id_to_label