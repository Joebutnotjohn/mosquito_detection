# 基于音频的蚊虫声音检测

本项目是 **Introduction to Probabilistic Machine Learning（概率机器学习导论）** 课程大作业，目标是利用机器学习方法识别音频中是否存在蚊虫声音。

项目使用 HumBugDB NeurIPS 2021 蚊虫音频数据，完成了原始数据检查、音频文件匹配、标签清洗、数据质量审计、防数据泄漏的数据集划分，并将在此基础上继续完成特征提取、模型训练、模型评价和分布外测试。

---

## 一、项目目标

本项目将蚊虫声音检测建模为二分类问题：

|  标签 | 类别               |
| --: | ---------------- |
| `0` | 背景声音（Background） |
| `1` | 蚊虫声音（Mosquito）   |

模型接收一段音频作为输入，并预测该音频中是否存在蚊虫声音。

---

## 二、项目当前进度

目前已经完成数据准备阶段，主要包括：

* Python与项目环境配置
* 原始CSV元数据检查
* 音频文件数量统计
* CSV记录与音频文件匹配
* 音频可读取性检查
* 原始标签清洗
* 二分类标签生成
* 异常数据记录
* 防止数据泄漏的分组设计
* 训练集、验证集和测试集划分
* 数据完整性检查
* 类别分布可视化
* 数据划分结果可视化

后续将在固定数据集的基础上继续完成：

* MFCC特征提取
* Log-Mel频谱特征提取
* 传统机器学习模型训练
* 深度学习模型训练
* 模型性能评价
* 分布外数据测试
* 错误样本分析

---

## 三、原始数据说明

原始元数据文件共包含：

| 项目          |    数量 |
| ----------- | ----: |
| 元数据记录总数     | 9,295 |
| 蚊虫声音记录      | 6,795 |
| 背景声音记录      | 1,900 |
| `audio`类型记录 |   600 |

原始标签位于CSV文件的 `sound_type` 字段中，共包含：

* `mosquito`
* `background`
* `audio`

其中：

* `mosquito` 映射为标签 `1`
* `background` 映射为标签 `0`
* `audio` 没有提供明确的蚊虫或背景标签，因此不参与本次有监督二分类训练

被排除的数据没有从原始数据中删除，而是单独记录在：

```text
reports/dropped_rows.csv
```

方便后续检查和追溯。

---

## 四、清洗后的数据集

数据清洗后，共保留：

| 类别     |    数量 |
| ------ | ----: |
| 背景声音   | 1,900 |
| 蚊虫声音   | 6,795 |
| 保留样本总数 | 8,695 |
| 排除样本数  |   600 |

清洗后的完整元数据保存在：

```text
data/processed/metadata_clean.csv
```

---

## 五、训练集、验证集和测试集划分

清洗后的8,695条数据按照约 `70% / 15% / 15%` 的比例划分。

最终划分结果如下：

| 数据集 |  样本总数 |  背景样本 |  蚊虫样本 |   蚊虫比例 |  分组数量 |
| --- | ----: | ----: | ----: | -----: | ----: |
| 训练集 | 6,085 | 1,335 | 4,750 | 78.06% | 2,265 |
| 验证集 | 1,307 |   281 | 1,026 | 78.50% |   486 |
| 测试集 | 1,303 |   284 | 1,019 | 78.20% |   486 |

三份固定数据文件分别为：

```text
data/splits/train.csv
data/splits/val.csv
data/splits/test.csv
```

后续所有成员必须直接读取这三份文件，不允许重新随机划分数据。

---

## 六、防止数据泄漏

该数据集中，一段较长的原始录音可能被切分成多个短音频样本。

例如，多个不同的音频文件可能都来源于同一个原始录音。如果直接按照单个样本随机划分，就可能出现：

```text
同一原始录音的一部分进入训练集
同一原始录音的另一部分进入测试集
```

这样模型可能记住录音设备、环境噪声或背景特征，而不是真正学习蚊虫声音，造成测试结果虚高。

因此，本项目采用基于 `group_id` 的分组划分方式。

`group_id` 根据以下原始录音信息生成：

* 原始录音名称
* 录音日期和时间
* 录音地点
* 录音设备
* 麦克风类型

具有相同 `group_id` 的样本必须进入同一个数据集。

程序已经验证：

* 训练集与验证集之间没有重复分组
* 训练集与测试集之间没有重复分组
* 验证集与测试集之间没有重复分组
* 三个数据集之间没有重复样本
* 所有清洗后的样本均被分配
* 每个数据集都同时包含背景声音和蚊虫声音

---

## 七、统一音频参数

所有成员必须使用相同的音频配置和随机种子。

| 参数       |        数值 |
| -------- | --------: |
| Python版本 |      3.10 |
| 随机种子     |        42 |
| 目标采样率    | 16,000 Hz |
| 声道       |       单声道 |
| 音频时长     |        2秒 |
| 采样点数量    |    32,000 |
| MFCC系数数量 |        20 |
| Mel频带数量  |        64 |

这些参数统一定义在：

```text
src/config.py
```

后续代码应从 `config.py` 导入参数，不要在不同成员的代码中重复定义不同数值。

---

## 八、音频文件与元数据的对应方式

原始CSV中的 `name` 字段表示原始录音名称，但并不是数据文件夹中实际保存的音频文件名。

实际下载的音频文件按照元数据中的 `id` 命名。

例如：

```text
CSV中的id：53
实际音频文件：53.wav
```

本项目使用：

```text
id → id.wav
```

建立CSV记录与音频文件之间的映射。

全部9,295条元数据均已完成文件匹配和可读取性检查。

完整检查结果保存在：

```text
reports/audio_id_mapping_audit.csv
```

---

## 九、项目目录结构

```text
mosquito_detection/
│
├── data/
│   ├── raw/
│   │   ├── audio/
│   │   │   └── 原始音频文件
│   │   └── metadata/
│   │       └── neurips_2021_zenodo_0_0_1.csv
│   │
│   ├── processed/
│   │   └── metadata_clean.csv
│   │
│   └── splits/
│       ├── train.csv
│       ├── val.csv
│       └── test.csv
│
├── figures/
│   └── data/
│       ├── class_distribution_clean.png
│       └── split_class_distribution.png
│
├── models/
│   └── 保存训练完成的模型
│
├── notebooks/
│   └── 保存最终Jupyter Notebook
│
├── reports/
│   ├── raw_metadata_columns.csv
│   ├── audio_id_mapping_audit.csv
│   ├── dropped_rows.csv
│   ├── data_cleaning_summary.csv
│   ├── split_summary.csv
│   └── split_assignment.csv
│
├── results/
│   └── 保存模型预测结果和评价指标
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── inspect_dataset.py
│   ├── verify_audio_mapping.py
│   ├── clean_metadata.py
│   └── create_splits.py
│
├── .gitignore
├── environment_lock.txt
├── requirements.txt
└── README.md
```

部分空文件夹可能不会显示在GitHub中，因为Git默认不会追踪空文件夹。

---

## 十、原始音频数据说明

完整音频数据体积较大，因此不上传到GitHub仓库。

以下目录已通过 `.gitignore` 排除：

```text
data/raw/audio/
```

使用本项目时，需要自行下载并解压原始音频数据，然后将其放到：

```text
data/raw/audio/
```

该目录允许包含多层子文件夹，例如：

```text
data/raw/audio/
├── humbugdb_neurips_2021_1/
│   ├── 1.wav
│   ├── 2.wav
│   └── ...
├── humbugdb_neurips_2021_2/
│   └── ...
└── ...
```

原始元数据文件应放在：

```text
data/raw/metadata/neurips_2021_zenodo_0_0_1.csv
```

---

## 十一、环境配置

### 1. 创建Conda环境

```bash
conda create -n mosquito310 python=3.10
```

激活环境：

```bash
conda activate mosquito310
```

### 2. 安装依赖

在项目根目录下执行：

```bash
python -m pip install -r requirements.txt
```

项目主要依赖包括：

* NumPy
* Pandas
* Matplotlib
* scikit-learn
* librosa
* SoundFile
* tqdm
* joblib
* PyTorch
* torchaudio
* Jupyter Notebook

### 3. 检查Python环境

```bash
python -c "import sys; print(sys.version); print(sys.executable)"
```

正确的解释器路径应指向：

```text
anaconda3/envs/mosquito310/python.exe
```

---

## 十二、运行数据处理流程

所有命令都应在项目根目录下执行。

### 第一步：检查原始数据

```bash
python src/inspect_dataset.py
```

该程序用于：

* 读取原始CSV
* 统计数据行数和列数
* 查看原始字段名称
* 检查缺失值
* 查看原始标签分布
* 查找可能的音频文件字段
* 统计音频文件数量
* 保存元数据字段检查报告

输出文件：

```text
reports/raw_metadata_columns.csv
```

---

### 第二步：验证音频映射

```bash
python src/verify_audio_mapping.py
```

该程序用于：

* 将CSV中的 `id` 与 `<id>.wav` 匹配
* 检查是否存在缺失音频
* 检查是否存在多余音频
* 检查是否存在重复编号
* 检查音频是否可以正常读取
* 检查音频采样率
* 检查音频时长

输出文件：

```text
reports/audio_id_mapping_audit.csv
```

---

### 第三步：清洗元数据

```bash
python src/clean_metadata.py
```

该程序用于：

* 统一标签格式
* 将 `background` 映射为 `0`
* 将 `mosquito` 映射为 `1`
* 排除不明确的 `audio` 标签
* 记录数据排除原因
* 生成相对音频路径
* 生成唯一 `sample_id`
* 生成防数据泄漏的 `group_id`
* 统计清洗后的类别分布

输出文件：

```text
data/processed/metadata_clean.csv
reports/dropped_rows.csv
reports/data_cleaning_summary.csv
figures/data/class_distribution_clean.png
```

---

### 第四步：划分数据集

```bash
python src/create_splits.py
```

该程序用于：

* 按照 `group_id` 进行分组划分
* 搜索接近70% / 15% / 15%的划分结果
* 保持三个数据集的类别比例接近
* 检查分组是否重叠
* 检查样本是否重复或遗漏
* 保存固定数据集
* 生成数据划分统计图

输出文件：

```text
data/splits/train.csv
data/splits/val.csv
data/splits/test.csv
reports/split_summary.csv
reports/split_assignment.csv
figures/data/split_class_distribution.png
```

---

## 十三、读取固定数据集

后续模型训练应直接读取三份CSV文件。

```python
import pandas as pd

train_df = pd.read_csv("data/splits/train.csv")
val_df = pd.read_csv("data/splits/val.csv")
test_df = pd.read_csv("data/splits/test.csv")
```

禁止再次执行：

```python
train_test_split(...)
```

训练集、验证集和测试集的用途分别为：

* 训练集：用于训练模型
* 验证集：用于模型选择和超参数调整
* 测试集：只用于最终模型评价

---

## 十四、模型开发规范

后续模型开发必须遵守以下规则：

1. 使用 `data/splits/train.csv` 训练模型。
2. 使用 `data/splits/val.csv` 选择模型和调整参数。
3. 使用 `data/splits/test.csv` 进行最终评价。
4. 不得重新随机划分数据。
5. 不得修改 `group_id`。
6. 不得修改标签映射规则。
7. 不得随意修改音频采样率和时长。
8. 从 `src/config.py` 导入统一参数。
9. 标准化器只能使用训练集拟合。
10. 验证集和测试集不得参与预处理参数拟合。
11. 训练完成的模型保存在 `models/`。
12. 模型预测结果保存在 `results/`。
13. 实验图表保存在 `figures/`。
14. PPT中的实验图必须能够通过代码或Notebook重新生成。

---

## 十五、计划采用的特征

### 传统音频特征

计划提取：

* MFCC
* 过零率
* 均方根能量
* 频谱质心
* 频谱带宽
* Chroma特征

### 时频特征

计划提取：

* Mel频谱
* Log-Mel频谱
* MFCC矩阵

---

## 十六、计划采用的模型

### 传统机器学习模型

* Logistic Regression
* Support Vector Machine
* Random Forest
* Gradient Boosting

### 深度学习模型

* Convolutional Neural Network
* 基于Log-Mel频谱的音频分类模型

---

## 十七、模型评价指标

模型将使用以下指标进行评价：

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* Confusion Matrix

由于数据集中蚊虫声音与背景声音的数量不平衡，因此不能只使用准确率评价模型。

项目将重点关注：

* 蚊虫类别的召回率
* F1-score
* 混淆矩阵
* 模型在分布外数据上的泛化能力

---

## 十八、结果文件说明

| 文件                           | 说明               |
| ---------------------------- | ---------------- |
| `raw_metadata_columns.csv`   | 原始元数据列名、类型和缺失值统计 |
| `audio_id_mapping_audit.csv` | 音频文件映射和质量检查结果    |
| `dropped_rows.csv`           | 被排除的数据及排除原因      |
| `data_cleaning_summary.csv`  | 数据清洗结果统计         |
| `split_summary.csv`          | 训练集、验证集和测试集统计    |
| `split_assignment.csv`       | 每个样本对应的数据集划分     |

---

## 十九、生成的图表

| 文件                             | 说明            |
| ------------------------------ | ------------- |
| `class_distribution_clean.png` | 清洗后的类别分布图     |
| `split_class_distribution.png` | 三个数据集的类别数量对比图 |

后续还将生成：

* 音频波形图
* Log-Mel频谱图
* 训练损失曲线
* 混淆矩阵
* ROC曲线
* 不同模型性能对比图

---

## 二十、小组分工

### 成员A：数据准备

负责：

* 项目环境配置
* 原始元数据检查
* 音频文件映射
* 音频质量检查
* 标签清洗
* 异常数据记录
* 数据集分组
* 训练集、验证集和测试集划分
* 数据泄漏检查
* 数据统计和可视化

### 成员B：特征提取与模型训练

负责：

* MFCC特征提取
* 传统机器学习模型
* Log-Mel频谱特征
* CNN模型设计
* 模型训练和参数调整

### 成员C：模型评价与结果整合

负责：

* 测试集评价
* Accuracy、Precision、Recall和F1计算
* 混淆矩阵绘制
* 不同模型性能比较
* 分布外数据测试
* 错误样本分析
* 最终PPT和结果整合

---

## 二十一、可复现性说明

项目统一使用随机种子：

```text
42
```

随机种子定义在：

```text
src/config.py
```

后续代码应同时设置：

* Python `random`
* NumPy
* scikit-learn
* PyTorch

项目同时提供：

```text
requirements.txt
environment_lock.txt
```

用于记录项目运行环境和依赖版本。

---

## 二十二、注意事项

* 原始音频文件不会上传到GitHub。
* `data/raw/audio/` 已加入 `.gitignore`。
* 大型模型文件可能不会上传到GitHub。
* 所有CSV中的音频路径均使用相对路径。
* 不允许在代码中写入个人电脑的绝对路径。
* 不允许随意覆盖固定的三份数据集。
* 不允许使用测试集进行模型调参。
* 不允许使用验证集或测试集拟合标准化器。
* Git不会自动追踪空文件夹，因此部分空目录可能不会显示在GitHub页面。

---

## 二十三、学术用途说明

本仓库用于课程学习、机器学习实验和学术研究。

原始音频数据的版权、许可和使用要求归原数据集提供方所有。本仓库不直接分发完整原始音频，使用者应遵守原数据集的相关许可规定。
