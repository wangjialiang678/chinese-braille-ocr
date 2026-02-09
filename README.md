# 中文盲文 OCR 识别与转换系统

将中文盲文页面照片识别为可读的汉字文本。MVP 版本聚焦古籍场景（纸张发黄/霉斑/磨损）。

## 架构

支持两条管线，通过参数切换：

```
管线 A（新，推荐）：
图片 → 预处理 → YOLOv8 检测 → 栅格恢复 → Unicode 盲文 → mT5 翻译 → 中文

管线 B（原始，兜底）：
图片 → 预处理 → AngelinaReader → 栅格恢复 → 规则解码/liblouis → Pinyin2Hanzi → 中文
```

## 项目状态

### 已完成

- [x] **预处理模块** (`preprocess.py`) - CLAHE/去噪/Top-hat/透视矫正
- [x] **YOLOv8 检测后端** (`yolo_detector.py`) - 从 HuggingFace 自动下载模型
- [x] **mT5 翻译后端** (`mt5_translator.py`) - Unicode 盲文直接翻译为中文 (BLEU 62.4)
- [x] **AngelinaReader 适配层** (`detector.py`) - BrailleDetector 接口 + DummyDetector
- [x] **栅格恢复** (`grid_recovery.py`) - 行聚类/列排序/列对齐
- [x] **盲文映射表** (`braille_tables.py`, `braille_map.py`) - 中文盲文 + YOLOv8 类名映射
- [x] **盲文解码器** (`decoder.py`) - 规则解码 + liblouis 回退
- [x] **拼音转汉字** (`chinese_converter.py`) - Pinyin2Hanzi DAG 模型
- [x] **端到端 Pipeline** (`pipeline.py`) - 可配置检测/翻译后端
- [x] **CLI 工具** (`scripts/recognize.py`) - 支持 `--backend` 和 `--translator` 参数
- [x] **双面盲文分离** - 翻转 trick
- [x] **测试套件** - 70 个测试全部通过

### 待完成

- [ ] AngelinaReader 模型权重（官方链接 404，代码已就绪）
- [ ] 真实盲文图片端到端测试
- [ ] liblouis 中文盲文表验证

## 快速开始

### 安装

```bash
cd braille-ocr

# 安装全部依赖（含 YOLOv8 + mT5）
pip install -e ".[all]"

# 或只装核心
pip install opencv-python numpy matplotlib Pinyin2Hanzi

# 可选: 分别安装后端
pip install ultralytics                    # YOLOv8 检测
pip install transformers sentencepiece     # mT5 翻译
```

### 运行测试

```bash
# 运行全部 70 个测试
python -m pytest tests/ -v
```

### 使用

```bash
# 自动选择最佳后端
python scripts/recognize.py braille_image.jpg

# 指定 YOLOv8 检测 + mT5 翻译
python scripts/recognize.py braille_image.jpg --backend yolo --translator mt5

# 使用规则引擎翻译（不需要 GPU）
python scripts/recognize.py braille_image.jpg --backend yolo --translator rule

# 保存中间结果
python scripts/recognize.py braille_image.jpg --save-steps --output-dir output/
```

### Python API

```python
from braille_ocr.pipeline import BrailleOCRPipeline

# 自动选择后端
pipeline = BrailleOCRPipeline()

# 或指定后端
pipeline = BrailleOCRPipeline(backend="yolo", translator="mt5")

result = pipeline.recognize("braille_image.jpg")

print(result.chinese_text)    # 汉字文本
print(result.braille_unicode) # 盲文 Unicode
print(result.num_cells)       # 检测到的 cell 数
print(pipeline.backend_info)  # {'backend': 'yolo', 'translator': 'mt5'}
```

### 后端选择

| 检测后端 | 说明 | 需安装 |
|----------|------|--------|
| `yolo` | YOLOv8 (推荐，从 HF 下载) | `ultralytics` |
| `angelina` | AngelinaReader RetinaNet | model.t7 权重 |
| `dummy` | 模拟检测（测试用） | 无 |
| `auto` | 依次尝试 yolo → angelina → dummy | - |

| 翻译后端 | 说明 | 需安装 |
|----------|------|--------|
| `mt5` | mT5 神经翻译 (推荐，BLEU 62.4) | `transformers`, `sentencepiece` |
| `rule` | 规则解码 + Pinyin2Hanzi | `Pinyin2Hanzi` |
| `auto` | 依次尝试 mt5 → rule | - |

## 项目结构

```
braille-ocr/
├── braille_ocr/
│   ├── __init__.py             # 模块入口
│   ├── pipeline.py             # 端到端流水线（后端可配置）
│   ├── preprocess.py           # 古籍图像预处理增强
│   ├── yolo_detector.py        # YOLOv8 盲文检测后端 [新]
│   ├── mt5_translator.py       # mT5 盲文→中文翻译后端 [新]
│   ├── braille_map.py          # YOLOv8 类名→cell label 映射 [新]
│   ├── detector.py             # AngelinaReader 适配 + DummyDetector
│   ├── grid_recovery.py        # 栅格恢复
│   ├── decoder.py              # 规则盲文解码 + liblouis
│   ├── chinese_converter.py    # 拼音→汉字
│   ├── braille_tables.py       # 中文盲文映射表
│   └── utils.py                # 工具函数
├── tests/
│   ├── test_new_backends.py    # YOLOv8 + mT5 测试（22个）[新]
│   ├── test_decoder.py         # 解码器测试（23个）
│   ├── test_detector.py        # 检测器测试（7个）
│   └── test_preprocess.py      # 预处理测试（18个）
├── scripts/
│   └── recognize.py            # CLI 入口
├── external/AngelinaReader/    # AngelinaReader 源码
└── INTEGRATION_GUIDE.md        # 集成指南
```

## HuggingFace 模型

| 模型 | HF ID | 大小 | 许可 |
|------|-------|------|------|
| YOLOv8 盲文检测 | `snoop2head/yolov8m-braille` | 25.9M params | MIT |
| mT5 中文翻译 | `Violet-yo/mt5-small-ft-Chinese-Braille` | 300M params | - |

首次使用时自动从 HuggingFace 下载，缓存在 `~/.cache/huggingface/`。

## 许可证

MIT
