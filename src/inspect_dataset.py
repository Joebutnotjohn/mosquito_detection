from collections import Counter

import pandas as pd

from src.config import (
    AUDIO_DIR,
    METADATA_FILE,
    REPORT_DIR,
)


# ============================================================
# 1. 自动创建报告文件夹
# ============================================================

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 2. 检查 CSV 和音频目录是否存在
# ============================================================

print("=" * 70)
print("1. 检查原始数据路径")
print("=" * 70)

print("CSV 路径：", METADATA_FILE)
print("CSV 是否存在：", METADATA_FILE.exists())

print("音频目录：", AUDIO_DIR)
print("音频目录是否存在：", AUDIO_DIR.exists())

if not METADATA_FILE.exists():
    raise FileNotFoundError(
        f"没有找到 CSV 文件：{METADATA_FILE}"
    )

if not AUDIO_DIR.exists():
    raise FileNotFoundError(
        f"没有找到音频目录：{AUDIO_DIR}"
    )


# ============================================================
# 3. 读取 CSV
# ============================================================

print("\n" + "=" * 70)
print("2. 读取 CSV")
print("=" * 70)

try:
    raw_metadata = pd.read_csv(
        METADATA_FILE,
        low_memory=False,
    )

except UnicodeDecodeError:
    raw_metadata = pd.read_csv(
        METADATA_FILE,
        encoding="latin1",
        low_memory=False,
    )

print("CSV 读取成功。")
print("CSV 行数和列数：", raw_metadata.shape)


# ============================================================
# 4. 查看原始列名
# ============================================================

print("\n" + "=" * 70)
print("3. CSV 原始列名")
print("=" * 70)

for index, column in enumerate(
    raw_metadata.columns
):
    print(index, repr(column))


# ============================================================
# 5. 查看前 5 行
# ============================================================

print("\n" + "=" * 70)
print("4. CSV 前 5 行")
print("=" * 70)

pd.set_option(
    "display.max_columns",
    None,
)

pd.set_option(
    "display.max_colwidth",
    150,
)

print(raw_metadata.head())


# ============================================================
# 6. 查看每一列的数据类型
# ============================================================

print("\n" + "=" * 70)
print("5. CSV 数据类型")
print("=" * 70)

print(raw_metadata.dtypes)


# ============================================================
# 7. 查看缺失值
# ============================================================

print("\n" + "=" * 70)
print("6. 每一列的缺失值数量")
print("=" * 70)

missing_values = (
    raw_metadata
    .isna()
    .sum()
    .sort_values(
        ascending=False
    )
)

print(missing_values)


# ============================================================
# 8. 搜索可能的标签列
# ============================================================

print("\n" + "=" * 70)
print("7. 可能的标签列")
print("=" * 70)

possible_label_columns = [
    column
    for column in raw_metadata.columns
    if any(
        keyword in str(column).lower()
        for keyword in [
            "sound",
            "label",
            "type",
            "class",
        ]
    )
]

for column in possible_label_columns:
    print("\n列名：", repr(column))

    print(
        raw_metadata[column]
        .value_counts(
            dropna=False
        )
        .head(30)
    )


# ============================================================
# 9. 搜索可能的音频路径或文件名列
# ============================================================

print("\n" + "=" * 70)
print("8. 可能的音频文件列")
print("=" * 70)

possible_file_columns = [
    column
    for column in raw_metadata.columns
    if any(
        keyword in str(column).lower()
        for keyword in [
            "file",
            "filename",
            "path",
            "audio",
            "name",
        ]
    )
]

for column in possible_file_columns:
    print("\n可能的文件列：", repr(column))
    print(raw_metadata[column].head(10))


# ============================================================
# 10. 扫描全部音频文件
# ============================================================

print("\n" + "=" * 70)
print("9. 扫描音频文件")
print("=" * 70)

supported_audio_extensions = {
    ".wav",
    ".flac",
    ".mp3",
    ".ogg",
    ".m4a",
}

all_audio_files = [
    path
    for path in AUDIO_DIR.rglob("*")
    if path.is_file()
    and path.suffix.lower()
    in supported_audio_extensions
]

print("找到的音频文件数量：", len(all_audio_files))


# ============================================================
# 11. 统计不同音频格式
# ============================================================

extension_counts = Counter(
    path.suffix.lower()
    for path in all_audio_files
)

print("音频格式统计：")

for extension, count in extension_counts.items():
    print(extension, count)


# ============================================================
# 12. 展示前 20 个音频文件路径
# ============================================================

print("\n前 20 个音频文件：")

for path in all_audio_files[:20]:
    print(
        path.relative_to(
            AUDIO_DIR
        )
    )


# ============================================================
# 13. 保存列名报告
# ============================================================

column_report = pd.DataFrame(
    {
        "column_index": range(
            len(raw_metadata.columns)
        ),
        "column_name": raw_metadata.columns,
        "data_type": [
            str(dtype)
            for dtype
            in raw_metadata.dtypes
        ],
        "missing_count": [
            int(
                raw_metadata[column]
                .isna()
                .sum()
            )
            for column
            in raw_metadata.columns
        ],
    }
)

column_report_path = (
    REPORT_DIR
    / "raw_metadata_columns.csv"
)

column_report.to_csv(
    column_report_path,
    index=False,
    encoding="utf-8-sig",
)

print("\n" + "=" * 70)
print("检查完成")
print("=" * 70)

print(
    "列名报告已保存：",
    column_report_path,
)