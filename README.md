# 中文盲文 OCR 识别与转换系统

将中文盲文页面照片识别为可读的汉字文本。MVP 版本聚焦古籍场景（纸张发黄/霉斑/磨损）。

## 架构

```
图片 → 预处理(CLAHE/去噪) → AngelinaReader(RetinaNet) → 栅格恢复 → 规则解码/liblouis → Pinyin2Hanzi → 汉字
```

## 项目状态

### 已完成

- [x] **预处理模块** (`preprocess.py`) - CLAHE/去噪/Top-hat/透视矫正
- [x] **检测器适配层** (`detector.py`) - BrailleDetector 接口 + DummyDetector
- [x] **栅格恢复** (`grid_recovery.py`) - 行聚类/列排序/列对齐
- [x] **盲文映射表** (`braille_tables.py`) - 23声母/33韵母/声调/标点
- [x] **盲文解码器** (`decoder.py`) - 规则解码 + liblouis 回退
- [x] **拼音转汉字** (`chinese_converter.py`) - Pinyin2Hanzi DAG 模型
- [x] **端到端 Pipeline** (`pipeline.py`) - 完整识别链路
- [x] **CLI 工具** (`scripts/recognize.py`)
- [x] **双面盲文分离** - 翻转 trick（亮度反转+水平翻转）
- [x] **测试套件** - 48 个测试全部通过
- [x] **AngelinaReader 集成代码** - 完整适配层（见 [INTEGRATION_GUIDE.md](./INTEGRATION_GUIDE.md)）

### 待完成

- [ ] **AngelinaReader 模型权重** - 官方下载链接已失效 (404)，代码已就绪，等待权重文件
- [ ] liblouis 中文盲文表验证
- [ ] 真实盲文图片端到端测试

## 快速开始

### 安装

```bash
cd braille-ocr

# 安装核心依赖
pip install opencv-python numpy matplotlib Pinyin2Hanzi

# 可选: 安装 liblouis（更好的盲文解码）
# macOS:
brew install liblouis
pip install louis
# Ubuntu:
# sudo apt-get install liblouis-dev python3-louis
```

### 运行测试

```bash
# 运行全部 48 个测试
python -m pytest tests/ -v

# 只运行解码器测试
python -m pytest tests/test_decoder.py -v
```

### 使用

```bash
# 命令行识别（当前使用模拟检测器）
python scripts/recognize.py path/to/braille_image.jpg

# 详细输出
python scripts/recognize.py input.jpg -v

# 保存中间结果
python scripts/recognize.py input.jpg --save-steps --output-dir output/

# 保存结果到文件
python scripts/recognize.py input.jpg -o result.txt
```

### Python API

```python
from braille_ocr.pipeline import BrailleOCRPipeline

pipeline = BrailleOCRPipeline()
result = pipeline.recognize("braille_image.jpg")

print(result.chinese_text)    # 汉字文本
print(result.pinyin_text)     # 拼音中间结果
print(result.braille_unicode) # 盲文 Unicode
print(result.num_cells)       # 检测到的 cell 数
```

### 单独使用解码器

```python
from braille_ocr.decoder import BrailleDecoder
from braille_ocr.chinese_converter import ChineseConverter

decoder = BrailleDecoder()
converter = ChineseConverter()

# 6-bit cell → 拼音
pinyin = decoder.decode([3, 1])  # "ba"

# 拼音 → 汉字
hanzi = converter.convert("zhong guo")  # "中国"
```

## 项目结构

```
braille-ocr/
├── braille_ocr/
│   ├── __init__.py             # 模块入口
│   ├── pipeline.py             # 端到端流水线
│   ├── preprocess.py           # 古籍图像预处理增强
│   ├── detector.py             # 盲文点检测（AngelinaReader 适配）
│   ├── grid_recovery.py        # 栅格恢复
│   ├── decoder.py              # 盲文解码（规则 + liblouis）
│   ├── chinese_converter.py    # 拼音→汉字（Pinyin2Hanzi）
│   ├── braille_tables.py       # 中文盲文映射表
│   └── utils.py                # 工具函数
├── tests/
│   ├── test_decoder.py         # 解码器测试（23个）
│   ├── test_detector.py        # 检测器测试（7个）
│   └── test_preprocess.py      # 预处理测试（18个）
├── scripts/
│   ├── recognize.py            # CLI 入口
│   ├── preprocess_cli.py       # 预处理命令行
│   └── generate_synthetic_braille.py
├── data/sample_images/
├── external/AngelinaReader/    # AngelinaReader 源码（需克隆，见集成指南）
└── INTEGRATION_GUIDE.md        # AngelinaReader 集成指南
```

## 技术栈

| 组件 | 技术 | 来源 |
|------|------|------|
| 点检测 | RetinaNet | AngelinaReader (MIT) |
| 盲文解码 | 规则引擎 + liblouis | 自研 + liblouis (LGPL-2.1) |
| 拼音→汉字 | Pinyin2Hanzi | Pinyin2Hanzi (MIT) |
| 图像处理 | OpenCV | OpenCV (Apache-2.0) |

## 许可证

MIT
