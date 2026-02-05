# AngelinaReader 集成指南

本文档说明如何完成 AngelinaReader 的集成，使 `BrailleDetector` 能够使用真实的 RetinaNet 模型进行盲文检测。

## 集成状态

| 项目 | 状态 | 说明 |
|------|------|------|
| 仓库克隆 | ✅ 完成 | `external/AngelinaReader/` |
| 代码适配 | ✅ 完成 | `detector.py` 已封装 `BrailleInference` |
| 依赖安装 | ✅ 完成 | torch, ovotools, albumentations 等 |
| 导入链路 | ✅ 通过 | `BrailleInference` 可正常导入 |
| 模型权重 | ❌ 不可用 | 官方下载链接已失效 (404) |

## 快速检查

运行状态检查脚本：

```bash
cd braille-ocr
python -m braille_ocr.detector
```

## 安装步骤

### 1. 克隆 AngelinaReader（已完成）

```bash
cd braille-ocr
git clone --recursive https://github.com/IlyaOvodov/AngelinaReader.git external/AngelinaReader
```

### 2. 安装依赖

```bash
# PyTorch (根据你的 CUDA 版本选择)
pip install torch torchvision

# 其他依赖
pip install pillow albumentations==0.4.5

# OvoTools (AngelinaReader 自定义工具库)
pip install git+https://github.com/IlyaOvodov/OvoTools.git@asi

# liblouis (可选，用于 Grade 2 英文盲文，中文盲文不需要)
# macOS: brew install liblouis && pip install louis
# Ubuntu: sudo apt-get install liblouis-dev python3-louis
```

### 3. 获取模型权重

**⚠️ 官方下载链接已失效。**

原始命令（目前返回 404）：
```bash
wget -O external/AngelinaReader/weights/model.t7 http://ovdv.ru/files/retina_chars_eced60.clr.008
```

参见 [GitHub Issue #54](https://github.com/IlyaOvodov/AngelinaReader/issues/54)，作者确认"模型暂时不可下载"。

**获取途径建议**：
1. 关注 AngelinaReader 仓库，等待作者恢复下载链接
2. 直接联系作者 (IlyaOvodov) 请求权重文件
3. 使用 AngelinaReader 的训练代码自行训练（需要标注数据）
4. 探索其他开源盲文检测模型作为替代

权重文件应放置在：
```
external/AngelinaReader/weights/model.t7
```

文件大小应为几十 MB。如果小于 10KB，说明下载异常。

### 4. 验证集成

```python
from braille_ocr.detector import BrailleDetector, check_model_status

# 检查状态
status = check_model_status()
print(status)  # ready=True 表示一切就绪

# 创建检测器
detector = BrailleDetector()

# 运行检测
import cv2
image = cv2.imread("path/to/braille_image.jpg")
detections = detector.detect(image)
for d in detections:
    print(f"Cell {d['label']}: bbox={d['bbox']}, conf={d['confidence']:.2f}")
```

## 架构说明

### 代码结构

```
braille_ocr/
├── detector.py              ← 我们的适配层
│   ├── BrailleDetector      ← 封装 AngelinaReader
│   ├── DummyDetector         ← 测试用模拟检测器
│   ├── check_model_status()  ← 状态检查
│   └── _setup_angelina_path()← 路径和 shim 设置
│
external/AngelinaReader/
├── model/
│   └── infer_retinanet.py   ← BrailleInference 类（核心推理）
├── braille_utils/
│   ├── postprocess.py        ← 后处理（行分组、对齐）
│   └── label_tools.py        ← 标签工具（0-63 ↔ Unicode）
├── data_utils/data.py        ← 图像预处理器
├── pytorch_retinanet/        ← RetinaNet 实现（git 子模块）
└── weights/
    ├── param.txt              ← 模型超参数
    └── model.t7               ← 模型权重（需手动下载）
```

### 数据流

```
OpenCV 图像 (BGR)
    ↓ detector.detect()
PIL Image (RGB)
    ↓ BrailleInference.run()
RetinaNet 推理 → boxes, labels, scores
    ↓ _convert_results()
标准格式: [{'bbox', 'label', 'confidence', 'center'}, ...]
    ↓ pipeline._recover_grid()
按行排列的 cell 序列: [[cell_val, ...], ...]
    ↓ decoder.decode()
拼音文本
    ↓ converter.convert()
汉字文本
```

### AngelinaReader 推理参数

| 参数 | 我们的设置 | 说明 |
|------|-----------|------|
| `lang` | `"RU"` | 检测阶段语言无关，只影响后处理文本 |
| `find_orientation` | `False` | 我们已在预处理中处理方向 |
| `process_2_sides` | `False`/`True` | 单面/双面检测 |
| `align_results` | `True` | 启用对齐矫正 |
| `draw_refined` | `DRAW_NONE` | 不绘制标注（节省性能） |
| `inference_width` | `1024` | 推理分辨率（越高越精确但越慢） |

### 双面检测

AngelinaReader 原生支持双面盲文检测：
- 正面：直接推理
- 背面：`-image + 水平翻转` 后推理（与我们之前实现的 flip trick 相同）

通过 `process_2_sides=True` 参数，一次调用同时获取正反面结果。

## 常见问题

### louis (liblouis) 导入失败

AngelinaReader 的 `postprocess.py` 强制导入 `louis`。我们的 `detector.py` 已内置 shim 模块来解决此问题。如果你需要完整的 liblouis 功能：

```bash
# macOS
brew install liblouis

# 确保 Python 能找到 louis
# louis Python 绑定随 liblouis 一起安装
```

### NumPy 版本冲突

AngelinaReader 需要 NumPy < 2.0（因为 albumentations 0.4.5 的 imgaug 依赖使用了已移除的 API）：

```bash
pip install "numpy<2"
```

### 无 GPU (CUDA)

`BrailleDetector` 自动检测 CUDA 可用性。如果没有 GPU，自动使用 CPU：

```python
detector = BrailleDetector(device="cpu")  # 强制 CPU
detector = BrailleDetector(device="auto") # 自动选择（默认）
```

CPU 推理会较慢，但功能完全一致。

## 备选方案

如果无法获取 AngelinaReader 权重，可考虑：

1. **自行训练 AngelinaReader**
   - 使用 [AngelinaDataset](https://github.com/IlyaOvodov/AngelinaDataset) 进行训练
   - 参考 `external/AngelinaReader/model/train.py`

2. **其他盲文检测模型**
   - YOLO 系列 (YOLOv8/v9) 训练自定义盲文检测
   - 使用 `torchvision.models.detection` 中的 RetinaNet/FCOS

3. **传统方法**
   - Hough 圆检测 + 点间距分析
   - 适合高质量扫描件，不适合拍照场景
