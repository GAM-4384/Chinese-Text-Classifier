from dataclasses import dataclass
from typing import Optional


@dataclass
class TrainConfig:
    """训练配置参数"""
    # 数据路径
    data_path: str = r"E:\My struggle\Bert\online_shopping_10_cats.csv"
    text_column: Optional[str] = None
    label_column: Optional[str] = None
    output_dir: str = "outputs"

    # 模型参数
    model_name: str = "bert-base-chinese"
    max_length: int = 128
    num_labels: Optional[int] = None

    # 训练参数
    train_batch_size: int = 16
    eval_batch_size: int = 16
    learning_rate: float = 2e-5
    num_train_epochs: int = 3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    seed: int = 42

    # 训练策略
    fp16: bool = True
    logging_steps: int = 50
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    save_total_limit: int = 2
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "f1"
    lr_scheduler_type: str = "linear"

    # 数据集划分比例
    test_size: float = 0.2
    valid_size: float = 0.5  # 从test中划分的比例