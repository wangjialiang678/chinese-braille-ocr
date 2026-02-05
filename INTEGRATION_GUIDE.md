# AngelinaReader 集成指南

本文档说明如何完成 AngelinaReader 的集成，使 `BrailleDetector` 能够使用真实的 RetinaNet 模型。

## 前置步骤

### 1. 克隆 AngelinaReader 仓库

```bash
cd /Users/michael/projects/无障碍设计/braille-ocr
git clone https://github.com/IlyaOvodov/AngelinaReader.git external/AngelinaReader
```

### 2. 探索代码结构

```bash
# 查看目录结构
ls -la external/AngelinaReader/

# 查看 README（了解使用方法）
cat external/AngelinaReader/README.md

# 查找 Python 文件
find external/AngelinaReader/ -name "*.py" | head -20

# 搜索关键词定位推理代码
grep -r "class.*RetinaNet" external/AngelinaReader/ --include="*.py"
grep -r "def.*detect" external/AngelinaReader/ --include="*.py"
grep -r "inference" external/AngelinaReader/ --include="*.py"
```

### 3. 查找预训练权重

查看 README 或 releases 页面，找到预训练权重的下载链接：

```bash
# 查看 README 中的权重链接
cat external/AngelinaReader/README.md | grep -i "weight\|model\|download"

# 或访问 GitHub releases
# https://github.com/IlyaOvodov/AngelinaReader/releases
```

## 集成步骤

### 步骤 1: 安装依赖

```bash
cd external/AngelinaReader

# 如果有 requirements.txt
pip install -r requirements.txt

# 或根据 README 指示安装
```

### 步骤 2: 下载预训练权重

```bash
# 根据 README 中的指示下载权重
# 例如：
wget <权重URL> -O weights/retinanet.pth

# 或使用提供的脚本
python scripts/download_weights.py
```

### 步骤 3: 测试 AngelinaReader

在修改我们的代码前，先确认 AngelinaReader 能正常运行：

```bash
cd external/AngelinaReader

# 运行示例（如果有）
python examples/detect_braille.py --image test.jpg

# 或进入 Python REPL 测试
python
>>> # 导入模块并测试
```

### 步骤 4: 定位推理接口

找到 AngelinaReader 的推理入口，需要确认：

1. **模型加载方式**
   - 模型类名（如 `RetinaNet`）
   - 模型加载函数（如 `load_model()`）
   - 权重文件路径

2. **推理接口**
   - 推理函数名（如 `detect(image)`）
   - 输入格式（图像尺寸、通道顺序、归一化）
   - 输出格式（检测框、类别、置信度）

3. **预处理和后处理**
   - 图像预处理流程
   - NMS 参数
   - 坐标映射

### 步骤 5: 修改 `detector.py`

根据 AngelinaReader 的实际接口，修改 `braille_ocr/detector.py` 中的 TODO 部分。

#### 5.1 添加导入

```python
# 在 detector.py 开头添加
import sys
from pathlib import Path

ANGELINA_ROOT = Path(__file__).parent.parent / "external" / "AngelinaReader"
sys.path.insert(0, str(ANGELINA_ROOT))

# 导入 AngelinaReader 的模块（根据实际结构调整）
from angelina_reader.model import RetinaNet  # 示例
from angelina_reader.inference import detect_braille  # 示例
```

#### 5.2 实现 `_load_model()`

```python
def _load_model(self):
    """加载 RetinaNet 模型"""
    import torch

    # 实例化模型
    model = RetinaNet(num_classes=64)

    # 加载权重
    checkpoint = torch.load(self.model_path, map_location=self.device)
    model.load_state_dict(checkpoint)

    # 设置为评估模式
    model.eval()

    # 移动到设备
    model.to(self.device)

    return model
```

#### 5.3 实现 `_preprocess()`

```python
def _preprocess(self, image: np.ndarray):
    """图像预处理"""
    import torch

    # 根据 AngelinaReader 的预处理流程调整
    # 示例：
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (800, 600))  # 根据模型输入尺寸调整
    normalized = resized / 255.0

    tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0).float()
    return tensor.to(self.device)
```

#### 5.4 实现 `detect()`

```python
def detect(self, image: np.ndarray) -> List[Dict]:
    """检测盲文 cell"""
    import torch

    # 预处理
    input_tensor = self._preprocess(image)

    # 推理
    with torch.no_grad():
        outputs = self.model(input_tensor)

    # 后处理
    results = self._postprocess(outputs, image.shape)

    return results
```

#### 5.5 实现 `_postprocess()`

```python
def _postprocess(self, outputs, original_shape) -> List[Dict]:
    """后处理"""
    # 根据 AngelinaReader 的输出格式解析
    # outputs 可能是一个包含 boxes, scores, labels 的字典或元组

    boxes = outputs['boxes']  # 示例
    scores = outputs['scores']
    labels = outputs['labels']

    results = []
    for box, score, label in zip(boxes, scores, labels):
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        results.append({
            'bbox': [float(x1), float(y1), float(x2), float(y2)],
            'label': int(label),
            'confidence': float(score),
            'center': (float(cx), float(cy))
        })

    return results
```

### 步骤 6: 集成栅格恢复（可选）

如果 AngelinaReader 有栅格恢复算法，可以在 `grid_recovery.py` 中集成：

```python
# 在 grid_recovery.py 中
from external.AngelinaReader.grid import recover_grid  # 示例

class AngelinaGridRecovery(GridRecovery):
    def recover(self, detections):
        # 转换格式并调用 AngelinaReader 的实现
        angelina_format = self._convert_to_angelina_format(detections)
        grid = recover_grid(angelina_format)
        return self._convert_from_angelina_format(grid)
```

### 步骤 7: 运行测试

```bash
cd /Users/michael/projects/无障碍设计/braille-ocr

# 运行测试
python tests/test_detector.py

# 或直接测试 detector
python braille_ocr/detector.py
```

## 常见问题

### Q1: ImportError - 找不到 AngelinaReader 模块

**问题**：`ModuleNotFoundError: No module named 'angelina_reader'`

**解决**：
1. 确认 `sys.path.insert()` 的路径正确
2. 检查 AngelinaReader 的包结构，可能需要调整导入路径
3. 如果 AngelinaReader 没有正式的包结构，可能需要直接导入 `.py` 文件：

```python
import importlib.util
spec = importlib.util.spec_from_file_location(
    "retinanet",
    str(ANGELINA_ROOT / "model" / "retinanet.py")
)
retinanet_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(retinanet_module)
RetinaNet = retinanet_module.RetinaNet
```

### Q2: 模型输出格式不确定

**解决**：
1. 在 AngelinaReader 中添加打印语句查看输出
2. 在 Python REPL 中交互式测试：

```python
from angelina_reader import detect
import cv2

image = cv2.imread("test.jpg")
outputs = detect(image)
print(type(outputs))
print(outputs.keys() if isinstance(outputs, dict) else outputs)
```

### Q3: 权重文件找不到或损坏

**解决**：
1. 检查权重文件是否完整下载：`ls -lh weights/`
2. 验证文件哈希（如果 README 提供）
3. 尝试重新下载

### Q4: GPU/CPU 兼容性问题

**解决**：
1. 确保使用 `map_location` 参数加载权重：
   ```python
   torch.load(path, map_location=self.device)
   ```
2. 在 CPU 上测试：
   ```python
   detector = BrailleDetector(device='cpu')
   ```

## 验证清单

集成完成后，确认以下功能正常：

- [ ] 模型能成功加载（不报错）
- [ ] 能对白纸图像运行推理（即使没有检测结果）
- [ ] 对包含盲文的图像能检测到 cell
- [ ] 检测结果格式正确（包含 bbox, label, confidence, center）
- [ ] 置信度在合理范围内（0.0-1.0）
- [ ] 坐标在图像范围内
- [ ] 双面检测功能正常
- [ ] 栅格恢复功能正常

## 下一步

集成完成后，可以：

1. 在真实盲文图像上测试
2. 调整置信度阈值
3. 优化预处理和后处理
4. 准备中文盲文数据集进行微调（如果需要）

## 备选方案

如果 AngelinaReader 集成困难，可以考虑：

1. **使用其他盲文检测模型**：
   - YOLO 系列（YOLOv8/v9）
   - Faster R-CNN
   - 从零训练

2. **简化集成**：
   - 只提取 RetinaNet 的权重
   - 用标准的 `torchvision.models.detection.retinanet_resnet50_fpn` 架构
   - 手动迁移权重

3. **使用 API 服务**：
   - 如果 AngelinaReader 提供在线 API，直接调用

---

**需要帮助？**
- 查看 AngelinaReader 的 Issues: https://github.com/IlyaOvodov/AngelinaReader/issues
- 或在我们的项目中创建 issue
