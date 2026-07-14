import pandas as pd

from src.audio_utils import load_audio
from src.config import (
    PROJECT_ROOT,
    TRAIN_FILE,
    VAL_FILE,
    TEST_FILE,
    SAMPLE_RATE,
    DURATION_SECONDS,
    NUM_SAMPLES,
)


split_files = {
    "train": TRAIN_FILE,
    "val": VAL_FILE,
    "test": TEST_FILE,
}


for split_name, split_file in split_files.items():
    dataframe = pd.read_csv(split_file)

    # 分别测试该集合中的第一条音频
    relative_audio_path = dataframe.iloc[0]["audio_path"]
    full_audio_path = PROJECT_ROOT / relative_audio_path

    waveform = load_audio(full_audio_path)

    print("=" * 60)
    print("数据集：", split_name)
    print("音频路径：", relative_audio_path)
    print("波形形状：", waveform.shape)
    print("数据类型：", waveform.dtype)
    print("最小值：", waveform.min())
    print("最大值：", waveform.max())

    assert waveform.shape == (NUM_SAMPLES,)
    assert len(waveform) == SAMPLE_RATE * DURATION_SECONDS


print("\n三个数据集的音频加载测试全部通过。")