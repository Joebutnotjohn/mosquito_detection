from pathlib import Path


# ============================================================
# 1. 项目根目录
# ============================================================

# config.py 位于 src 文件夹中，parents[1] 指向整个项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# 2. 全组固定随机种子
# ============================================================

SEED = 42


# ============================================================
# 3. 全组固定音频参数
# ============================================================

SAMPLE_RATE = 16_000
DURATION_SECONDS = 2.0
NUM_SAMPLES = int(SAMPLE_RATE * DURATION_SECONDS)

N_MFCC = 20
N_MELS = 64

# ============================================================
# 数据集划分参数
# ============================================================

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# 搜索多个候选分组方案，从中选择类别比例和样本量最合理的一组
SPLIT_SEARCH_TRIALS = 500


# ============================================================
# 4. 标签规则
# ============================================================

LABEL_MAP = {
    "background": 0,
    "mosquito": 1,
}


# ============================================================
# 5. 数据目录
# ============================================================

DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
AUDIO_DIR = RAW_DATA_DIR / "audio"
METADATA_DIR = RAW_DATA_DIR / "metadata"

PROCESSED_DATA_DIR = DATA_DIR / "processed"
SPLIT_DATA_DIR = DATA_DIR / "splits"


# ============================================================
# 6. 其他输出目录
# ============================================================

FIGURE_DIR = PROJECT_ROOT / "figures" / "data"
REPORT_DIR = PROJECT_ROOT / "reports"
MODEL_DIR = PROJECT_ROOT / "models"
RESULT_DIR = PROJECT_ROOT / "results"
HANDOFF_DIR = PROJECT_ROOT / "handoff"


# ============================================================
# 7. 固定文件路径
# ============================================================

METADATA_FILE = (
    METADATA_DIR
    / "neurips_2021_zenodo_0_0_1.csv"
)

CLEAN_METADATA_FILE = (
    PROCESSED_DATA_DIR
    / "metadata_clean.csv"
)

TRAIN_FILE = SPLIT_DATA_DIR / "train.csv"
VAL_FILE = SPLIT_DATA_DIR / "val.csv"
TEST_FILE = SPLIT_DATA_DIR / "test.csv"

DROPPED_ROWS_FILE = (
    REPORT_DIR
    / "dropped_rows.csv"
)

AUDIO_AUDIT_FILE = (
    REPORT_DIR
    / "audio_file_audit.csv"
)

DATA_SUMMARY_FILE = (
    REPORT_DIR
    / "data_cleaning_summary.csv"
)

AUDIO_MAPPING_AUDIT_FILE = (
    REPORT_DIR
    / "audio_id_mapping_audit.csv"
)

CLASS_DISTRIBUTION_FIGURE = (
    FIGURE_DIR
    / "class_distribution_clean.png"
)

SPLIT_SUMMARY_FILE = (
    REPORT_DIR
    / "split_summary.csv"
)

SPLIT_ASSIGNMENT_FILE = (
    REPORT_DIR
    / "split_assignment.csv"
)

SPLIT_FIGURE_FILE = (
    FIGURE_DIR
    / "split_class_distribution.png"
)