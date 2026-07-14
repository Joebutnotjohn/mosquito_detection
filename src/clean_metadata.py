from hashlib import sha1

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    LABEL_MAP,
    PROCESSED_DATA_DIR,
    REPORT_DIR,
    FIGURE_DIR,
    AUDIO_MAPPING_AUDIT_FILE,
    CLEAN_METADATA_FILE,
    DROPPED_ROWS_FILE,
    DATA_SUMMARY_FILE,
    CLASS_DISTRIBUTION_FIGURE,
)


# ============================================================
# 1. 创建输出目录
# ============================================================

PROCESSED_DATA_DIR.mkdir(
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
# 2. 检查音频映射报告
# ============================================================

print("=" * 70)
print("1. 检查输入文件")
print("=" * 70)

print(
    "音频映射报告：",
    AUDIO_MAPPING_AUDIT_FILE,
)

print(
    "文件是否存在：",
    AUDIO_MAPPING_AUDIT_FILE.exists(),
)

if not AUDIO_MAPPING_AUDIT_FILE.exists():
    raise FileNotFoundError(
        "没有找到 audio_id_mapping_audit.csv。"
        "请先运行 verify_audio_mapping.py。"
    )


# ============================================================
# 3. 读取映射与审计结果
# ============================================================

metadata = pd.read_csv(
    AUDIO_MAPPING_AUDIT_FILE,
    low_memory=False,
)

print("\n" + "=" * 70)
print("2. 读取映射报告")
print("=" * 70)

print("原始记录数：", len(metadata))
print("列数：", len(metadata.columns))


# ============================================================
# 4. 检查必要字段
# ============================================================

required_columns = [
    "id",
    "name",
    "length",
    "sample_rate",
    "record_datetime",
    "sound_type",
    "mic_type",
    "device_type",
    "place",
    "relative_audio_path",
    "audio_readable",
]

missing_columns = [
    column
    for column in required_columns
    if column not in metadata.columns
]

if missing_columns:
    raise ValueError(
        f"映射报告缺少必要字段：{missing_columns}"
    )

print("必要字段检查通过。")


# ============================================================
# 5. 标准化 audio_readable
# ============================================================

# CSV 读入后，布尔值可能是 bool，
# 也可能被读取为字符串 True / False。
if metadata["audio_readable"].dtype == bool:
    audio_readable = metadata[
        "audio_readable"
    ].copy()

else:
    audio_readable = (
        metadata["audio_readable"]
        .astype("string")
        .str.strip()
        .str.lower()
        .map(
            {
                "true": True,
                "false": False,
            }
        )
    )

metadata["audio_readable_clean"] = (
    audio_readable
)


# ============================================================
# 6. 保留原始标签并清洗标签文本
# ============================================================

metadata["sound_type_original"] = (
    metadata["sound_type"]
)

metadata["sound_type_clean"] = (
    metadata["sound_type"]
    .astype("string")
    .str.strip()
    .str.lower()
)

print("\n" + "=" * 70)
print("3. 原始标签统计")
print("=" * 70)

print(
    metadata["sound_type_clean"]
    .value_counts(dropna=False)
)


# ============================================================
# 7. 创建二分类标签
# ============================================================

metadata["label"] = (
    metadata["sound_type_clean"]
    .map(LABEL_MAP)
)

print("\n标签映射：")

print(
    metadata[
        [
            "sound_type_clean",
            "label",
        ]
    ]
    .drop_duplicates()
    .sort_values(
        "sound_type_clean",
        na_position="last",
    )
)


# ============================================================
# 8. 建立删除原因列
# ============================================================

metadata["drop_reason"] = ""


def add_drop_reason(
    dataframe: pd.DataFrame,
    mask: pd.Series,
    reason: str,
) -> None:
    """
    为符合条件的记录添加删除原因。

    如果一条记录同时有多个问题，
    使用分号连接多个原因。
    """
    current_reason = dataframe.loc[
        mask,
        "drop_reason",
    ]

    dataframe.loc[
        mask,
        "drop_reason",
    ] = np.where(
        current_reason.eq(""),
        reason,
        current_reason + ";" + reason,
    )


# ============================================================
# 9. 标记标签问题
# ============================================================

missing_sound_type_mask = (
    metadata["sound_type_clean"].isna()
)

add_drop_reason(
    metadata,
    missing_sound_type_mask,
    "missing_sound_type",
)

unsupported_sound_type_mask = (
    metadata["sound_type_clean"]
    .notna()
    & metadata["label"].isna()
)

add_drop_reason(
    metadata,
    unsupported_sound_type_mask,
    "unsupported_sound_type",
)


# ============================================================
# 10. 标记音频文件问题
# ============================================================

missing_audio_path_mask = (
    metadata["relative_audio_path"].isna()
)

add_drop_reason(
    metadata,
    missing_audio_path_mask,
    "audio_file_not_found",
)

unreadable_audio_mask = (
    metadata["relative_audio_path"].notna()
    & metadata[
        "audio_readable_clean"
    ].ne(True)
)

add_drop_reason(
    metadata,
    unreadable_audio_mask,
    "audio_unreadable",
)


# ============================================================
# 11. 标记无效基础字段
# ============================================================

invalid_id_mask = (
    metadata["id"].isna()
)

add_drop_reason(
    metadata,
    invalid_id_mask,
    "missing_id",
)

duplicate_id_mask = (
    metadata["id"].duplicated(
        keep=False
    )
)

add_drop_reason(
    metadata,
    duplicate_id_mask,
    "duplicate_id",
)

invalid_length_mask = (
    metadata["length"].isna()
    | metadata["length"].le(0)
)

add_drop_reason(
    metadata,
    invalid_length_mask,
    "invalid_audio_length",
)

invalid_sample_rate_mask = (
    metadata["sample_rate"].isna()
    | metadata["sample_rate"].le(0)
)

add_drop_reason(
    metadata,
    invalid_sample_rate_mask,
    "invalid_sample_rate",
)


# ============================================================
# 12. 输出删除原因统计
# ============================================================

print("\n" + "=" * 70)
print("4. 删除原因统计")
print("=" * 70)

dropped_mask = metadata[
    "drop_reason"
].ne("")

print(
    metadata.loc[
        dropped_mask,
        "drop_reason",
    ].value_counts()
)


# ============================================================
# 13. 生成相对音频路径
# ============================================================

# CSV 中只保存相对于项目根目录的路径。
metadata["audio_path"] = (
    "data/raw/audio/"
    + metadata[
        "relative_audio_path"
    ].astype("string")
)

# 如果音频路径本身为空，不能变成字符串 "<NA>"。
metadata.loc[
    metadata["relative_audio_path"].isna(),
    "audio_path",
] = pd.NA


# ============================================================
# 14. 建立防止数据泄漏的原始录音分组
# ============================================================

group_columns = [
    "name",
    "record_datetime",
    "place",
    "device_type",
    "mic_type",
]

for column in group_columns:
    metadata[column] = (
        metadata[column]
        .astype("string")
        .fillna("unknown")
        .str.strip()
        .str.lower()
    )

metadata["group_key_raw"] = (
    metadata[group_columns]
    .agg("||".join, axis=1)
)


def create_group_id(
    group_key: str,
) -> str:
    """
    根据原始录音相关字段生成稳定的分组编号。
    """
    digest = sha1(
        group_key.encode("utf-8")
    ).hexdigest()[:12]

    return f"group_{digest}"


metadata["group_id"] = (
    metadata["group_key_raw"]
    .apply(create_group_id)
)


# ============================================================
# 15. 建立固定样本编号
# ============================================================

metadata["id"] = (
    metadata["id"]
    .astype("Int64")
)

metadata["sample_id"] = (
    metadata["id"]
    .apply(
        lambda value: (
            f"sample_{int(value):06d}"
            if pd.notna(value)
            else pd.NA
        )
    )
)


# ============================================================
# 16. 生成删除记录
# ============================================================

dropped_rows = metadata[
    metadata["drop_reason"].ne("")
].copy()

dropped_rows = (
    dropped_rows
    .sort_values(
        ["drop_reason", "id"]
    )
    .reset_index(drop=True)
)

dropped_rows.to_csv(
    DROPPED_ROWS_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 17. 生成清洗后数据
# ============================================================

clean_metadata = metadata[
    metadata["drop_reason"].eq("")
].copy()

clean_metadata["label"] = (
    clean_metadata["label"]
    .astype(int)
)

clean_metadata = (
    clean_metadata
    .sort_values("id")
    .reset_index(drop=True)
)


# ============================================================
# 18. 整理输出列顺序
# ============================================================

preferred_columns = [
    "sample_id",
    "id",
    "audio_path",
    "relative_audio_path",
    "group_id",
    "name",
    "sound_type_original",
    "sound_type_clean",
    "label",
    "length",
    "sample_rate",
    "actual_sample_rate",
    "actual_channels",
    "actual_duration",
    "record_datetime",
    "species",
    "gender",
    "fed",
    "plurality",
    "age",
    "method",
    "mic_type",
    "device_type",
    "country",
    "district",
    "province",
    "place",
    "location_type",
]

existing_preferred_columns = [
    column
    for column in preferred_columns
    if column in clean_metadata.columns
]

remaining_columns = [
    column
    for column in clean_metadata.columns
    if column
    not in existing_preferred_columns
    and column
    not in [
        "drop_reason",
        "group_key_raw",
        "audio_readable_clean",
    ]
]

clean_metadata = clean_metadata[
    existing_preferred_columns
    + remaining_columns
]


# ============================================================
# 19. 保存清洗后的元数据
# ============================================================

clean_metadata.to_csv(
    CLEAN_METADATA_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 20. 生成清洗总结
# ============================================================

summary_records = [
    {
        "metric": "raw_total_rows",
        "value": len(metadata),
    },
    {
        "metric": "clean_total_rows",
        "value": len(clean_metadata),
    },
    {
        "metric": "dropped_total_rows",
        "value": len(dropped_rows),
    },
    {
        "metric": "clean_background_rows",
        "value": int(
            (
                clean_metadata["label"]
                == 0
            ).sum()
        ),
    },
    {
        "metric": "clean_mosquito_rows",
        "value": int(
            (
                clean_metadata["label"]
                == 1
            ).sum()
        ),
    },
    {
        "metric": "clean_unique_groups",
        "value": int(
            clean_metadata[
                "group_id"
            ].nunique()
        ),
    },
    {
        "metric": "clean_unique_original_names",
        "value": int(
            clean_metadata[
                "name"
            ].nunique()
        ),
    },
]

data_summary = pd.DataFrame(
    summary_records
)

data_summary.to_csv(
    DATA_SUMMARY_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 21. 绘制清洗后类别分布
# ============================================================

class_counts = (
    clean_metadata["label"]
    .value_counts()
    .sort_index()
)

plot_labels = [
    "Background",
    "Mosquito",
]

plot_values = [
    int(class_counts.get(0, 0)),
    int(class_counts.get(1, 0)),
]

plt.figure(
    figsize=(7, 5)
)

bars = plt.bar(
    plot_labels,
    plot_values,
)

plt.title(
    "Class Distribution After Data Cleaning"
)

plt.xlabel(
    "Class"
)

plt.ylabel(
    "Number of Samples"
)

for bar, value in zip(
    bars,
    plot_values,
):
    plt.text(
        bar.get_x()
        + bar.get_width() / 2,
        value,
        str(value),
        ha="center",
        va="bottom",
    )

plt.tight_layout()

plt.savefig(
    CLASS_DISTRIBUTION_FIGURE,
    dpi=300,
    bbox_inches="tight",
)

plt.close()


# ============================================================
# 22. 最终检查
# ============================================================

print("\n" + "=" * 70)
print("5. 清洗后数据检查")
print("=" * 70)

print(
    "清洗后总记录数：",
    len(clean_metadata),
)

print(
    "删除记录数：",
    len(dropped_rows),
)

print("\n清洗后标签统计：")

print(
    clean_metadata["label"]
    .value_counts()
    .sort_index()
)

print(
    "\n清洗后唯一 group_id 数量：",
    clean_metadata[
        "group_id"
    ].nunique(),
)

print(
    "清洗后唯一 name 数量：",
    clean_metadata[
        "name"
    ].nunique(),
)


# 标签必须只包含 0 和 1。
assert set(
    clean_metadata["label"].unique()
) == {0, 1}

# sample_id 必须唯一。
assert (
    clean_metadata[
        "sample_id"
    ].is_unique
)

# id 必须唯一。
assert clean_metadata["id"].is_unique

# 音频路径不得缺失。
assert (
    clean_metadata[
        "audio_path"
    ].notna().all()
)

# group_id 不得缺失。
assert (
    clean_metadata[
        "group_id"
    ].notna().all()
)

print("\n全部数据质量检查通过。")


# ============================================================
# 23. 输出文件位置
# ============================================================

print("\n" + "=" * 70)
print("6. 输出文件")
print("=" * 70)

print(
    "清洗后元数据：",
    CLEAN_METADATA_FILE,
)

print(
    "删除记录：",
    DROPPED_ROWS_FILE,
)

print(
    "清洗总结：",
    DATA_SUMMARY_FILE,
)

print(
    "类别分布图：",
    CLASS_DISTRIBUTION_FIGURE,
)