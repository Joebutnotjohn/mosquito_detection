from pathlib import Path
from typing import Union

import librosa
import numpy as np

from src.config import (
    SAMPLE_RATE,
    DURATION_SECONDS,
    NUM_SAMPLES,
)


def pad_or_trim(
    waveform: np.ndarray,
    target_length: int = NUM_SAMPLES,
) -> np.ndarray:
    """
    将音频统一为固定长度。

    音频短于目标长度时，在末尾补零；
    音频长于目标长度时，截取前 target_length 个采样点。
    """
    if len(waveform) < target_length:
        padding_length = target_length - len(waveform)

        waveform = np.pad(
            waveform,
            (0, padding_length),
            mode="constant",
        )

    elif len(waveform) > target_length:
        waveform = waveform[:target_length]

    return waveform.astype(np.float32)


def load_audio(
    audio_path: Union[str, Path],
) -> np.ndarray:
    """
    按照全组统一规则加载音频：

    1. 重采样为 16000 Hz；
    2. 转换为单声道；
    3. 最多读取 2 秒；
    4. 补零或截断为 32000 个采样点。

    Parameters
    ----------
    audio_path:
        音频文件路径。

    Returns
    -------
    waveform:
        shape 为 (32000,) 的 float32 数组。
    """
    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(
            f"找不到音频文件：{audio_path}"
        )

    waveform, _ = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True,
        duration=DURATION_SECONDS,
    )

    waveform = pad_or_trim(
        waveform,
        target_length=NUM_SAMPLES,
    )

    return waveform