from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

from src.config import (
    SEED,
    AUDIO_DIR,
    METADATA_FILE,
    REPORT_DIR,
)


# ============================================================
# 1. 创建输出目录
# ============================================================

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 2. 读取元数据
# ============================================================

metadata = pd.read_csv(
    METADATA_FILE,
    low_memory=False,
)

print("=" * 70)
print("1. 元数据基本信息")
print("=" * 70)

print("元数据记录数：", len(metadata))
print("唯一 id 数量：", metadata["id"].nunique())
print("重复 id 数量：", metadata["id"].duplicated().sum())
print("缺失 id 数量：", metadata["id"].isna().sum())


# ============================================================
# 3. 搜索所有 WAV 文件
# ============================================================

all_wav_files = sorted(
    AUDIO_DIR.rglob("*.wav")
)

print("\n" + "=" * 70)
print("2. 音频文件基本信息")
print("=" * 70)

print("WAV 文件数量：", len(all_wav_files))


# ============================================================
# 4. 从音频文件名中提取数字 id
# ============================================================

audio_records = []

for audio_path in all_wav_files:
    file_stem = audio_path.stem

    # 例如 100.wav 的 stem 是 100
    if file_stem.isdigit():
        audio_id = int(file_stem)
    else:
        audio_id = np.nan

    audio_records.append(
        {
            "audio_id": audio_id,
            "file_name": audio_path.name,
            "relative_audio_path": audio_path.relative_to(
                AUDIO_DIR
            ).as_posix(),
        }
    )

audio_index = pd.DataFrame(audio_records)

print(
    "数字文件名数量：",
    audio_index["audio_id"].notna().sum(),
)

print(
    "非数字文件名数量：",
    audio_index["audio_id"].isna().sum(),
)

print(
    "重复音频 id 数量：",
    audio_index["audio_id"]
    .dropna()
    .duplicated()
    .sum(),
)


# ============================================================
# 5. 将 CSV 中的 id 与音频文件 id 合并
# ============================================================

mapping = metadata.merge(
    audio_index,
    how="left",
    left_on="id",
    right_on="audio_id",
    validate="one_to_one",
)

matched_count = mapping[
    "relative_audio_path"
].notna().sum()

missing_count = mapping[
    "relative_audio_path"
].isna().sum()

metadata_ids = set(
    metadata["id"].astype(int)
)

audio_ids = set(
    audio_index["audio_id"]
    .dropna()
    .astype(int)
)

extra_audio_ids = audio_ids - metadata_ids
missing_audio_ids = metadata_ids - audio_ids

print("\n" + "=" * 70)
print("3. CSV 与音频匹配结果")
print("=" * 70)

print("成功匹配记录数：", matched_count)
print("无法找到音频的记录数：", missing_count)
print("CSV 中有但音频中没有的 id 数量：", len(missing_audio_ids))
print("音频中有但 CSV 中没有的 id 数量：", len(extra_audio_ids))

if missing_audio_ids:
    print(
        "部分缺失音频 id：",
        sorted(missing_audio_ids)[:20],
    )

if extra_audio_ids:
    print(
        "部分多余音频 id：",
        sorted(extra_audio_ids)[:20],
    )


# ============================================================
# 6. 查看 name 列的重复情况
# ============================================================

print("\n" + "=" * 70)
print("4. 原始录音 name 列统计")
print("=" * 70)

print("name 总记录数：", len(metadata))
print("唯一 name 数量：", metadata["name"].nunique())

name_counts = (
    metadata["name"]
    .value_counts()
    .sort_values(ascending=False)
)

print("\n包含片段最多的前 15 个 name：")
print(name_counts.head(15))


# ============================================================
# 7. 检查每个音频文件是否可以读取
# ============================================================

print("\n" + "=" * 70)
print("5. 检查音频文件")
print("=" * 70)

audit_records = []

for row in tqdm(
    mapping.itertuples(index=False),
    total=len(mapping),
    desc="检查音频文件",
):
    relative_path = row.relative_audio_path

    # 找不到文件时直接记录
    if pd.isna(relative_path):
        audit_records.append(
            {
                "id": row.id,
                "relative_audio_path": pd.NA,
                "audio_readable": False,
                "actual_sample_rate": np.nan,
                "actual_channels": np.nan,
                "actual_duration": np.nan,
                "metadata_sample_rate": row.sample_rate,
                "metadata_length": row.length,
                "sample_rate_match": False,
                "duration_difference": np.nan,
                "audio_error": "audio_file_not_found",
            }
        )
        continue

    full_path = AUDIO_DIR / relative_path

    try:
        info = sf.info(full_path)

        actual_duration = (
            info.frames / info.samplerate
            if info.samplerate > 0
            else np.nan
        )

        duration_difference = abs(
            actual_duration - float(row.length)
        )

        audit_records.append(
            {
                "id": row.id,
                "relative_audio_path": relative_path,
                "audio_readable": True,
                "actual_sample_rate": info.samplerate,
                "actual_channels": info.channels,
                "actual_duration": actual_duration,
                "metadata_sample_rate": row.sample_rate,
                "metadata_length": row.length,
                "sample_rate_match": (
                    info.samplerate
                    == int(row.sample_rate)
                ),
                "duration_difference": duration_difference,
                "audio_error": pd.NA,
            }
        )

    except Exception as error:
        audit_records.append(
            {
                "id": row.id,
                "relative_audio_path": relative_path,
                "audio_readable": False,
                "actual_sample_rate": np.nan,
                "actual_channels": np.nan,
                "actual_duration": np.nan,
                "metadata_sample_rate": row.sample_rate,
                "metadata_length": row.length,
                "sample_rate_match": False,
                "duration_difference": np.nan,
                "audio_error": str(error),
            }
        )


audio_audit = pd.DataFrame(
    audit_records
)


# ============================================================
# 8. 输出音频检查结果
# ============================================================

print("\n" + "=" * 70)
print("6. 音频检查结果")
print("=" * 70)

print(
    "可正常读取音频：",
    audio_audit["audio_readable"].sum(),
)

print(
    "无法读取音频：",
    (~audio_audit["audio_readable"]).sum(),
)

print(
    "采样率与 CSV 一致：",
    audio_audit["sample_rate_match"].sum(),
)

print(
    "采样率与 CSV 不一致：",
    (~audio_audit["sample_rate_match"]).sum(),
)

valid_duration_difference = (
    audio_audit["duration_difference"]
    .dropna()
)

if not valid_duration_difference.empty:
    print(
        "最大时长差异（秒）：",
        valid_duration_difference.max(),
    )

    print(
        "平均时长差异（秒）：",
        valid_duration_difference.mean(),
    )


# ============================================================
# 9. 保存完整映射和检查报告
# ============================================================

output_report = mapping.merge(
    audio_audit,
    how="left",
    on=[
        "id",
        "relative_audio_path",
    ],
)

output_path = (
    REPORT_DIR
    / "audio_id_mapping_audit.csv"
)

output_report.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig",
)

print("\n" + "=" * 70)
print("检查完成")
print("=" * 70)

print("映射报告已保存：", output_path)