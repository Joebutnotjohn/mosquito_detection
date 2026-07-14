from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit

from src.config import (
    SEED,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
    SPLIT_SEARCH_TRIALS,
    PROJECT_ROOT,
    CLEAN_METADATA_FILE,
    SPLIT_DATA_DIR,
    REPORT_DIR,
    FIGURE_DIR,
    TRAIN_FILE,
    VAL_FILE,
    TEST_FILE,
    SPLIT_SUMMARY_FILE,
    SPLIT_ASSIGNMENT_FILE,
    SPLIT_FIGURE_FILE,
)


# ============================================================
# 1. 创建输出目录
# ============================================================

SPLIT_DATA_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 2. 检查划分比例
# ============================================================

ratio_sum = (
    TRAIN_RATIO
    + VAL_RATIO
    + TEST_RATIO
)

if not np.isclose(ratio_sum, 1.0):
    raise ValueError(
        "TRAIN_RATIO、VAL_RATIO 和 TEST_RATIO 的和必须等于 1。"
    )

print("=" * 75)
print("1. 数据集划分配置")
print("=" * 75)

print("随机种子：", SEED)
print("训练集比例：", TRAIN_RATIO)
print("验证集比例：", VAL_RATIO)
print("测试集比例：", TEST_RATIO)
print("候选方案搜索次数：", SPLIT_SEARCH_TRIALS)


# ============================================================
# 3. 读取清洗后元数据
# ============================================================

if not CLEAN_METADATA_FILE.exists():
    raise FileNotFoundError(
        f"没有找到清洗后的数据：{CLEAN_METADATA_FILE}"
    )

metadata = pd.read_csv(
    CLEAN_METADATA_FILE,
    low_memory=False,
)

print("\n" + "=" * 75)
print("2. 读取清洗后数据")
print("=" * 75)

print("样本总数：", len(metadata))
print("字段数量：", len(metadata.columns))


# ============================================================
# 4. 检查必要字段
# ============================================================

required_columns = [
    "sample_id",
    "id",
    "audio_path",
    "group_id",
    "label",
]

missing_columns = [
    column
    for column in required_columns
    if column not in metadata.columns
]

if missing_columns:
    raise ValueError(
        f"metadata_clean.csv 缺少必要字段：{missing_columns}"
    )

if metadata["sample_id"].isna().any():
    raise ValueError(
        "sample_id 中存在缺失值。"
    )

if not metadata["sample_id"].is_unique:
    raise ValueError(
        "sample_id 不是唯一的。"
    )

if metadata["group_id"].isna().any():
    raise ValueError(
        "group_id 中存在缺失值。"
    )

if metadata["audio_path"].isna().any():
    raise ValueError(
        "audio_path 中存在缺失值。"
    )

if set(metadata["label"].unique()) != {0, 1}:
    raise ValueError(
        "label 必须且只能包含 0 和 1。"
    )

metadata["label"] = (
    metadata["label"]
    .astype(int)
)

print("必要字段和标签检查通过。")


# ============================================================
# 5. 检查 CSV 中的相对路径
# ============================================================

absolute_path_rows = metadata[
    "audio_path"
].apply(
    lambda value: Path(str(value)).is_absolute()
)

if absolute_path_rows.any():
    wrong_paths = metadata.loc[
        absolute_path_rows,
        "audio_path",
    ].head(10)

    raise ValueError(
        "发现绝对路径，必须改为相对路径：\n"
        f"{wrong_paths}"
    )

print("所有 audio_path 均为相对路径。")


# ============================================================
# 6. 检查所有音频是否仍然存在
# ============================================================

file_exists = metadata[
    "audio_path"
].apply(
    lambda relative_path: (
        PROJECT_ROOT / relative_path
    ).exists()
)

missing_file_count = int(
    (~file_exists).sum()
)

print(
    "当前无法找到的音频数量：",
    missing_file_count,
)

if missing_file_count > 0:
    missing_examples = metadata.loc[
        ~file_exists,
        [
            "sample_id",
            "audio_path",
        ],
    ].head(20)

    raise FileNotFoundError(
        "部分音频文件不存在：\n"
        f"{missing_examples}"
    )


# ============================================================
# 7. 查看分组基本情况
# ============================================================

group_statistics = (
    metadata
    .groupby(
        "group_id",
        as_index=False,
    )
    .agg(
        total_samples=(
            "sample_id",
            "count",
        ),
        mosquito_samples=(
            "label",
            "sum",
        ),
    )
)

group_statistics[
    "background_samples"
] = (
    group_statistics["total_samples"]
    - group_statistics["mosquito_samples"]
)

group_statistics[
    "mosquito_ratio"
] = (
    group_statistics["mosquito_samples"]
    / group_statistics["total_samples"]
)

print("\n" + "=" * 75)
print("3. group_id 统计")
print("=" * 75)

print(
    "唯一 group_id 数量：",
    metadata["group_id"].nunique(),
)

print(
    "每组最少样本数：",
    group_statistics["total_samples"].min(),
)

print(
    "每组最多样本数：",
    group_statistics["total_samples"].max(),
)

print(
    "每组平均样本数：",
    group_statistics["total_samples"].mean(),
)

mixed_label_groups = group_statistics[
    (
        group_statistics["mosquito_samples"] > 0
    )
    & (
        group_statistics["background_samples"] > 0
    )
]

print(
    "同时包含蚊子和背景的 group 数量：",
    len(mixed_label_groups),
)


# ============================================================
# 8. 定义候选划分评分函数
# ============================================================

def calculate_split_score(
    complete_df: pd.DataFrame,
    first_df: pd.DataFrame,
    second_df: pd.DataFrame,
    target_second_ratio: float,
) -> float:
    """
    评价一个候选划分方案。

    分数越小越好，主要考虑：
    1. 第二部分样本数是否接近目标比例；
    2. 第一部分蚊子比例是否接近总体；
    3. 第二部分蚊子比例是否接近总体。
    """

    overall_positive_ratio = (
        complete_df["label"].mean()
    )

    actual_second_ratio = (
        len(second_df)
        / len(complete_df)
    )

    size_difference = abs(
        actual_second_ratio
        - target_second_ratio
    )

    first_class_difference = abs(
        first_df["label"].mean()
        - overall_positive_ratio
    )

    second_class_difference = abs(
        second_df["label"].mean()
        - overall_positive_ratio
    )

    # 样本数量比例比类别比例权重稍高
    score = (
        2.0 * size_difference
        + first_class_difference
        + second_class_difference
    )

    return float(score)


# ============================================================
# 9. 搜索最佳分组划分
# ============================================================

def find_best_group_split(
    dataframe: pd.DataFrame,
    second_ratio: float,
    base_seed: int,
    search_trials: int,
):
    """
    在多个 GroupShuffleSplit 结果中，
    选择样本比例和类别比例最合理的一组。

    返回：
    第一部分、第二部分、所用随机种子、评分。
    """

    best_result = None
    best_score = np.inf

    for trial_index in range(
        search_trials
    ):
        current_seed = (
            base_seed
            + trial_index
        )

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=second_ratio,
            random_state=current_seed,
        )

        first_indices, second_indices = next(
            splitter.split(
                dataframe,
                y=dataframe["label"],
                groups=dataframe["group_id"],
            )
        )

        first_df = dataframe.iloc[
            first_indices
        ].copy()

        second_df = dataframe.iloc[
            second_indices
        ].copy()

        # 两部分都必须同时包含背景和蚊子
        if first_df["label"].nunique() < 2:
            continue

        if second_df["label"].nunique() < 2:
            continue

        score = calculate_split_score(
            complete_df=dataframe,
            first_df=first_df,
            second_df=second_df,
            target_second_ratio=second_ratio,
        )

        if score < best_score:
            best_score = score
            best_result = (
                first_df,
                second_df,
                current_seed,
                score,
            )

    if best_result is None:
        raise RuntimeError(
            "没有找到同时包含两个类别的有效分组方案。"
        )

    return best_result


# ============================================================
# 10. 第一次划分：train 与 temporary
# ============================================================

temporary_ratio = (
    VAL_RATIO
    + TEST_RATIO
)

(
    train_df,
    temporary_df,
    first_split_seed,
    first_split_score,
) = find_best_group_split(
    dataframe=metadata,
    second_ratio=temporary_ratio,
    base_seed=SEED,
    search_trials=SPLIT_SEARCH_TRIALS,
)

print("\n" + "=" * 75)
print("4. 第一次划分结果")
print("=" * 75)

print("使用随机种子：", first_split_seed)
print("候选方案评分：", first_split_score)
print("训练集样本数：", len(train_df))
print("临时集合样本数：", len(temporary_df))


# ============================================================
# 11. 第二次划分：temporary 分为 val 和 test
# ============================================================

test_ratio_within_temporary = (
    TEST_RATIO
    / temporary_ratio
)

(
    val_df,
    test_df,
    second_split_seed,
    second_split_score,
) = find_best_group_split(
    dataframe=temporary_df,
    second_ratio=test_ratio_within_temporary,
    base_seed=SEED + 10_000,
    search_trials=SPLIT_SEARCH_TRIALS,
)

print("\n" + "=" * 75)
print("5. 第二次划分结果")
print("=" * 75)

print("使用随机种子：", second_split_seed)
print("候选方案评分：", second_split_score)
print("验证集样本数：", len(val_df))
print("测试集样本数：", len(test_df))


# ============================================================
# 12. 添加固定 split 字段
# ============================================================

train_df["split"] = "train"
val_df["split"] = "val"
test_df["split"] = "test"


# ============================================================
# 13. 固定排序
# ============================================================

train_df = (
    train_df
    .sort_values("sample_id")
    .reset_index(drop=True)
)

val_df = (
    val_df
    .sort_values("sample_id")
    .reset_index(drop=True)
)

test_df = (
    test_df
    .sort_values("sample_id")
    .reset_index(drop=True)
)


# ============================================================
# 14. 数据泄漏检查
# ============================================================

train_groups = set(
    train_df["group_id"]
)

val_groups = set(
    val_df["group_id"]
)

test_groups = set(
    test_df["group_id"]
)

assert train_groups.isdisjoint(
    val_groups
), "训练集和验证集存在 group_id 重叠。"

assert train_groups.isdisjoint(
    test_groups
), "训练集和测试集存在 group_id 重叠。"

assert val_groups.isdisjoint(
    test_groups
), "验证集和测试集存在 group_id 重叠。"


train_samples = set(
    train_df["sample_id"]
)

val_samples = set(
    val_df["sample_id"]
)

test_samples = set(
    test_df["sample_id"]
)

assert train_samples.isdisjoint(
    val_samples
)

assert train_samples.isdisjoint(
    test_samples
)

assert val_samples.isdisjoint(
    test_samples
)


# ============================================================
# 15. 完整性检查
# ============================================================

total_split_samples = (
    len(train_df)
    + len(val_df)
    + len(test_df)
)

assert total_split_samples == len(
    metadata
), "划分后样本总数与清洗后总数不一致。"

all_split_sample_ids = (
    train_samples
    | val_samples
    | test_samples
)

assert len(all_split_sample_ids) == len(
    metadata
), "存在样本重复分配或未被分配。"

for split_name, split_df in {
    "train": train_df,
    "val": val_df,
    "test": test_df,
}.items():
    assert (
        split_df["label"].nunique()
        == 2
    ), f"{split_name} 中没有同时包含两个类别。"


print("\n" + "=" * 75)
print("6. 数据泄漏与完整性检查")
print("=" * 75)

print("三个集合之间没有 group_id 重叠。")
print("三个集合之间没有 sample_id 重叠。")
print("全部样本均且仅被分配一次。")
print("三个集合均同时包含背景和蚊子。")


# ============================================================
# 16. 保存三份固定 CSV
# ============================================================

train_df.to_csv(
    TRAIN_FILE,
    index=False,
    encoding="utf-8-sig",
)

val_df.to_csv(
    VAL_FILE,
    index=False,
    encoding="utf-8-sig",
)

test_df.to_csv(
    TEST_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 17. 生成划分总结
# ============================================================

def create_split_summary(
    split_name: str,
    split_df: pd.DataFrame,
) -> dict:
    total_samples = len(split_df)

    background_samples = int(
        (
            split_df["label"]
            == 0
        ).sum()
    )

    mosquito_samples = int(
        (
            split_df["label"]
            == 1
        ).sum()
    )

    return {
        "split": split_name,
        "total_samples": total_samples,
        "sample_ratio": (
            total_samples
            / len(metadata)
        ),
        "background_samples": background_samples,
        "mosquito_samples": mosquito_samples,
        "background_ratio": (
            background_samples
            / total_samples
        ),
        "mosquito_ratio": (
            mosquito_samples
            / total_samples
        ),
        "unique_groups": int(
            split_df["group_id"].nunique()
        ),
    }


split_summary = pd.DataFrame(
    [
        create_split_summary(
            "train",
            train_df,
        ),
        create_split_summary(
            "val",
            val_df,
        ),
        create_split_summary(
            "test",
            test_df,
        ),
    ]
)

split_summary.to_csv(
    SPLIT_SUMMARY_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 18. 保存完整划分清单
# ============================================================

split_assignment = pd.concat(
    [
        train_df[
            [
                "sample_id",
                "id",
                "group_id",
                "label",
                "audio_path",
                "split",
            ]
        ],
        val_df[
            [
                "sample_id",
                "id",
                "group_id",
                "label",
                "audio_path",
                "split",
            ]
        ],
        test_df[
            [
                "sample_id",
                "id",
                "group_id",
                "label",
                "audio_path",
                "split",
            ]
        ],
    ],
    ignore_index=True,
)

split_assignment = (
    split_assignment
    .sort_values("sample_id")
    .reset_index(drop=True)
)

split_assignment.to_csv(
    SPLIT_ASSIGNMENT_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 19. 绘制三个集合的类别分布
# ============================================================

plot_summary = (
    split_summary
    .set_index("split")
    .loc[
        [
            "train",
            "val",
            "test",
        ]
    ]
)

x_positions = np.arange(
    len(plot_summary)
)

bar_width = 0.35

plt.figure(
    figsize=(9, 5)
)

background_bars = plt.bar(
    x_positions
    - bar_width / 2,
    plot_summary[
        "background_samples"
    ],
    bar_width,
    label="Background",
)

mosquito_bars = plt.bar(
    x_positions
    + bar_width / 2,
    plot_summary[
        "mosquito_samples"
    ],
    bar_width,
    label="Mosquito",
)

plt.xticks(
    x_positions,
    [
        "Train",
        "Validation",
        "Test",
    ],
)

plt.xlabel(
    "Dataset Split"
)

plt.ylabel(
    "Number of Samples"
)

plt.title(
    "Class Distribution Across Dataset Splits"
)

plt.legend()

for bars in [
    background_bars,
    mosquito_bars,
]:
    for bar in bars:
        value = int(
            bar.get_height()
        )

        plt.text(
            bar.get_x()
            + bar.get_width() / 2,
            value,
            str(value),
            ha="center",
            va="bottom",
            fontsize=8,
        )

plt.tight_layout()

plt.savefig(
    SPLIT_FIGURE_FILE,
    dpi=300,
    bbox_inches="tight",
)

plt.close()


# ============================================================
# 20. 输出最终结果
# ============================================================

print("\n" + "=" * 75)
print("7. 最终数据集划分结果")
print("=" * 75)

print(
    split_summary.to_string(
        index=False
    )
)

print("\n输出文件：")
print("训练集：", TRAIN_FILE)
print("验证集：", VAL_FILE)
print("测试集：", TEST_FILE)
print("划分总结：", SPLIT_SUMMARY_FILE)
print("完整划分清单：", SPLIT_ASSIGNMENT_FILE)
print("类别分布图：", SPLIT_FIGURE_FILE)

print("\n数据集划分完成。")