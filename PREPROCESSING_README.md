# 盲文图像预处理模块

## 功能概述

本模块实现了针对古籍盲文场景的图像预处理功能，专门优化处理以下问题：

- 纸张发黄、光照不均
- 霉斑、磨损、褶皱
- 盲文压印浅、对比度低

## 快速开始

### 1. 安装依赖

```bash
pip install opencv-python numpy matplotlib
```

### 2. 基本使用

```python
from braille_ocr import BraillePreprocessor, load_image, save_image

# 加载图片
image = load_image("path/to/braille_page.jpg")

# 创建预处理器
preprocessor = BraillePreprocessor()

# 预处理
processed = preprocessor.process(image, perspective_correct=True, enhance=True)

# 保存结果
save_image(processed, "path/to/output.png")
```

### 3. 参数调优

```python
# 针对不同退化程度调整参数
preprocessor = BraillePreprocessor(
    clahe_clip_limit=3.0,        # CLAHE 对比度限制 (3.0-4.0 适合古籍)
    clahe_tile_size=8,           # CLAHE 分块大小
    denoise_strength=15,         # 去噪强度 (10-20)
    tophat_kernel_size=15        # Top-hat 核大小 (略大于盲文点直径)
)
```

## 预处理流程

### 完整流水线

1. **灰度化** - 简化后续处理
2. **透视矫正**（可选）- 矫正倾斜拍摄的页面
3. **CLAHE 对比度增强** - 增强微弱的盲文压印
4. **非局部均值去噪** - 抑制背景噪声，保留边缘
5. **Top-hat 形态学增强** - 突出局部凸起（盲文点）
6. **归一化** - 充分利用动态范围

### 各步骤详解

#### CLAHE (Contrast Limited Adaptive Histogram Equalization)

```python
# 自适应对比度增强
enhanced = preprocessor.enhance_contrast(gray_image)
```

- **目的**: 增强盲文压印产生的微弱阴影
- **原理**: 分块处理，每个小块独立均衡化
- **参数**: `clahe_clip_limit` 控制增强强度（越大越强，但噪声也越多）

#### 非局部均值去噪

```python
# 去噪但保留边缘
denoised = preprocessor.denoise(image)
```

- **目的**: 抑制霉斑、纸纹等背景噪声
- **原理**: 寻找相似区域进行加权平均
- **参数**: `denoise_strength` 控制去噪强度（10-20 推荐）

#### Top-hat 形态学增强

```python
# 突出局部凸起
tophat = preprocessor.tophat_enhance(gray_image)
```

- **目的**: 增强盲文点，抑制背景
- **原理**: top-hat = 原图 - 开操作结果
- **参数**: `tophat_kernel_size` 应略大于盲文点直径

## 测试

### 运行单元测试

```bash
cd braille-ocr
pytest tests/test_preprocess.py -v
```

### 生成测试图片

如果没有真实的盲文图片，可以生成合成的测试图片：

```bash
# 生成三种退化程度的合成盲文图片
python scripts/generate_synthetic_braille.py

# 或下载 AngelinaReader 的测试图片（需要网络）
python scripts/download_test_images.py
```

### 可视化演示

使用 Jupyter Notebook 查看预处理效果：

```bash
cd notebooks
jupyter notebook 01_preprocessing_demo.ipynb
```

## 使用示例

### 示例 1: 批量处理

```python
from pathlib import Path
from braille_ocr import BraillePreprocessor, load_image, save_image, resize_keep_aspect

preprocessor = BraillePreprocessor()

input_dir = Path("data/raw")
output_dir = Path("data/processed")
output_dir.mkdir(exist_ok=True)

for img_path in input_dir.glob("*.jpg"):
    print(f"处理: {img_path.name}")

    # 加载和缩放
    image = load_image(str(img_path))
    image = resize_keep_aspect(image, max_size=1600)

    # 预处理
    processed = preprocessor.process(image)

    # 保存
    save_image(processed, str(output_dir / f"processed_{img_path.name}"))
```

### 示例 2: 可视化流水线

```python
from braille_ocr import BraillePreprocessor, load_image, visualize_pipeline_steps

preprocessor = BraillePreprocessor()
image = load_image("test.jpg")

# 手动执行各步骤
steps = {}
steps['原图'] = image
steps['灰度化'] = preprocessor.to_grayscale(image)
steps['CLAHE增强'] = preprocessor.enhance_contrast(steps['灰度化'])
steps['去噪'] = preprocessor.denoise(steps['CLAHE增强'])
steps['Top-hat'] = preprocessor.tophat_enhance(steps['去噪'])
steps['归一化'] = preprocessor.normalize(steps['Top-hat'])

# 显示
visualize_pipeline_steps(steps)
```

### 示例 3: 参数调优

```python
from braille_ocr import BraillePreprocessor, load_image, visualize_pipeline_steps

image = load_image("test.jpg")

# 测试不同参数
configs = [
    {'name': '默认', 'clahe_clip_limit': 3.0, 'denoise_strength': 15},
    {'name': '强增强', 'clahe_clip_limit': 4.0, 'denoise_strength': 10},
    {'name': '弱增强', 'clahe_clip_limit': 2.0, 'denoise_strength': 20},
]

results = {}
for config in configs:
    preprocessor = BraillePreprocessor(
        clahe_clip_limit=config['clahe_clip_limit'],
        denoise_strength=config['denoise_strength']
    )
    results[config['name']] = preprocessor.process(image)

visualize_pipeline_steps(results)
```

## 文件结构

```
braille-ocr/
├── braille_ocr/
│   ├── __init__.py              # 模块入口
│   ├── preprocess.py            # 预处理核心类
│   └── utils.py                 # 工具函数
├── tests/
│   └── test_preprocess.py       # 单元测试
├── scripts/
│   ├── generate_synthetic_braille.py   # 生成合成测试图片
│   └── download_test_images.py         # 下载真实测试图片
├── notebooks/
│   └── 01_preprocessing_demo.ipynb     # 演示 Notebook
└── data/
    ├── sample_images/           # 测试图片
    └── processed/               # 处理结果
```

## API 参考

### BraillePreprocessor

主要预处理类。

#### 初始化参数

- `clahe_clip_limit` (float): CLAHE 对比度限制，默认 3.0
- `clahe_tile_size` (int): CLAHE 分块大小，默认 8
- `denoise_strength` (int): 去噪强度，默认 15
- `tophat_kernel_size` (int): Top-hat 核大小，默认 15

#### 方法

- `process(image, perspective_correct=True, enhance=True)`: 完整预处理流水线
- `to_grayscale(image)`: 灰度化
- `correct_perspective(image)`: 透视矫正
- `enhance_contrast(gray)`: CLAHE 增强
- `denoise(image)`: 非局部均值去噪
- `tophat_enhance(gray)`: Top-hat 增强
- `normalize(image)`: 归一化
- `process_for_detection(image)`: 为检测模型准备的预处理

### 工具函数

- `load_image(path)`: 加载图片（支持中文路径）
- `save_image(image, path)`: 保存图片（支持中文路径）
- `resize_keep_aspect(image, max_size)`: 保持宽高比缩放
- `visualize_detections(image, detections)`: 可视化检测结果
- `visualize_pipeline_steps(steps)`: 可视化流水线各步骤
- `print_image_info(image, name)`: 打印图像信息
- `get_image_stats(image)`: 获取图像统计信息

## 参数调优建议

### 针对不同退化程度

| 退化程度 | clahe_clip_limit | denoise_strength | tophat_kernel_size |
|---------|------------------|------------------|--------------------|
| 轻度    | 2.0-2.5          | 20               | 10-12              |
| 中度    | 3.0-3.5          | 15               | 15                 |
| 重度    | 4.0-5.0          | 10-12            | 18-20              |

### 常见问题

1. **盲文点不够清晰**
   - 增大 `clahe_clip_limit` (3.0 → 4.0)
   - 增大 `tophat_kernel_size` (15 → 20)

2. **噪声过多**
   - 增大 `denoise_strength` (15 → 20)
   - 减小 `clahe_clip_limit` (3.0 → 2.5)

3. **盲文点被过度模糊**
   - 减小 `denoise_strength` (15 → 10)
   - 调整 `tophat_kernel_size` 匹配盲文点大小

## 性能

在典型的 800x600 图像上：

- 完整流水线: ~0.5-1.0 秒
- 仅灰度化: <0.01 秒
- CLAHE: ~0.05 秒
- 去噪: ~0.3-0.5 秒 (最耗时)
- Top-hat: ~0.05 秒

## 下一步

预处理后的图像可以输入到：

1. **AngelinaReader 检测模型** - 检测盲文方格位置
2. **自定义分类器** - 识别每个方格的盲文字符
3. **louis 库** - 解码盲文到文本
4. **拼音转汉字模块** - 转换为中文

## 许可证

MIT License
