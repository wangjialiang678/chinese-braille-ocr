# 快速开始指南 - 图像预处理模块

## 1. 生成测试图片

```bash
cd /Users/michael/projects/无障碍设计/braille-ocr
python scripts/generate_synthetic_braille.py
```

这会在 `data/sample_images/` 生成三张合成的盲文图片：
- `synthetic_light.png` - 轻度退化
- `synthetic_medium.png` - 中度退化
- `synthetic_heavy.png` - 重度退化

## 2. 运行测试

```bash
pytest tests/test_preprocess.py -v
```

应该看到所有测试通过。

## 3. 命令行工具

### 处理单张图片

```bash
python scripts/preprocess_cli.py data/sample_images/synthetic_medium.png \
    -o data/processed/output.png \
    --perspective \
    -v
```

### 批量处理

```bash
python scripts/preprocess_cli.py data/sample_images/ \
    -o data/processed/ \
    --batch \
    --clahe 3.5
```

### 自定义参数（重度退化）

```bash
python scripts/preprocess_cli.py data/sample_images/synthetic_heavy.png \
    -o data/processed/heavy_processed.png \
    --clahe 4.0 \
    --denoise 12 \
    --tophat 20
```

## 4. Python API

### 最简单的用法

```python
from braille_ocr import BraillePreprocessor, load_image, save_image

# 加载
image = load_image("data/sample_images/synthetic_medium.png")

# 处理
preprocessor = BraillePreprocessor()
result = preprocessor.process(image)

# 保存
save_image(result, "output.png")
```

### 查看每一步的效果

```python
from braille_ocr import BraillePreprocessor, load_image, visualize_pipeline_steps

preprocessor = BraillePreprocessor()
image = load_image("data/sample_images/synthetic_medium.png")

# 执行各步骤
steps = {
    '原图': image,
    '灰度化': preprocessor.to_grayscale(image),
}

gray = steps['灰度化']
steps['CLAHE增强'] = preprocessor.enhance_contrast(gray)
steps['去噪'] = preprocessor.denoise(steps['CLAHE增强'])
steps['Top-hat'] = preprocessor.tophat_enhance(steps['去噪'])
steps['最终结果'] = preprocessor.normalize(steps['Top-hat'])

# 可视化（需要在 Jupyter 或支持 matplotlib 的环境）
visualize_pipeline_steps(steps)
```

## 5. Jupyter Notebook 演示

```bash
cd notebooks
jupyter notebook 01_preprocessing_demo.ipynb
```

这个 Notebook 包含：
- 加载测试图片
- 可视化预处理流水线
- 参数调优实验
- 批量处理示例
- 性能测试

## 6. 下载真实测试图片（可选）

如果需要真实的盲文图片测试：

```bash
python scripts/download_test_images.py
```

这会尝试从 AngelinaReader 仓库下载测试图片。如果下载失败（网络问题），可以使用合成图片进行测试。

## 常见问题

### Q: 如何调整参数？

A: 根据图片退化程度调整：

| 退化程度 | 命令示例 |
|---------|---------|
| 轻度 | `--clahe 2.5 --denoise 20 --tophat 12` |
| 中度 | `--clahe 3.0 --denoise 15 --tophat 15` (默认) |
| 重度 | `--clahe 4.0 --denoise 12 --tophat 20` |

### Q: 处理速度慢怎么办？

A: 使用 `--max-size` 限制图片大小：

```bash
python scripts/preprocess_cli.py input.jpg -o output.png --max-size 1600
```

### Q: 想看详细的处理过程？

A: 使用 `-v` 参数：

```bash
python scripts/preprocess_cli.py input.jpg -o output.png -v
```

## 下一步

预处理完成后，可以：

1. 将处理后的图像输入到 **AngelinaReader** 检测模型
2. 识别盲文方格的位置
3. 使用 **louis** 库解码盲文
4. 转换为中文文本

详见主项目 README。
