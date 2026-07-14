from src.config import (
    PROJECT_ROOT,
    SEED,
    SAMPLE_RATE,
    DURATION_SECONDS,
    NUM_SAMPLES,
    N_MFCC,
    N_MELS,
    LABEL_MAP,
    AUDIO_DIR,
    METADATA_FILE,
)


print("项目根目录：", PROJECT_ROOT)

print("\n固定参数：")
print("随机种子：", SEED)
print("采样率：", SAMPLE_RATE)
print("音频时长：", DURATION_SECONDS)
print("音频采样点数量：", NUM_SAMPLES)
print("MFCC数量：", N_MFCC)
print("Mel数量：", N_MELS)
print("标签映射：", LABEL_MAP)

print("\n数据路径：")
print("音频目录：", AUDIO_DIR)
print("CSV路径：", METADATA_FILE)