"""
Braille Detector - 盲文点检测适配层

基于 AngelinaReader 的 RetinaNet 模型，提供标准化的检测接口。

AngelinaReader 使用 RetinaNet 进行盲文符号检测，输出 64 类（0-63 的 6-bit 盲文 cell）。
本模块封装其推理接口，使其与我们的 pipeline 兼容。
"""

import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# AngelinaReader 根目录
ANGELINA_ROOT = Path(__file__).parent.parent / "external" / "AngelinaReader"


def _setup_angelina_path():
    """将 AngelinaReader 及其依赖添加到 Python path"""
    angelina_str = str(ANGELINA_ROOT)
    if angelina_str not in sys.path:
        sys.path.insert(0, angelina_str)
    # pytorch_retinanet 是子模块，也需要在 path 中
    retinanet_path = str(ANGELINA_ROOT / "pytorch_retinanet")
    if retinanet_path not in sys.path:
        sys.path.insert(0, retinanet_path)

    # 如果 louis (liblouis) 不可用，安装一个 shim 模块。
    # AngelinaReader 的 postprocess.py 强制导入 louis，但我们只需要
    # 检测结果（boxes/labels/scores），不需要 Grade 2 翻译功能。
    if "louis" not in sys.modules:
        try:
            import louis
        except (ImportError, OSError, TypeError):
            import types
            louis_shim = types.ModuleType("louis")
            louis_shim.version = lambda: "shim-0.0"
            louis_shim.translateString = lambda *a, **kw: ("", [])
            louis_shim.translate = lambda *a, **kw: ("", [])
            sys.modules["louis"] = louis_shim
            logger.info("louis (liblouis) 不可用，已安装 shim（检测功能不受影响）")


def _check_angelina_available() -> bool:
    """检查 AngelinaReader 及其依赖是否可用"""
    if not ANGELINA_ROOT.exists():
        return False
    weights_file = ANGELINA_ROOT / "weights" / "model.t7"
    if not weights_file.exists():
        return False
    # 检查 weights 是否是真实的模型文件（不是 404 HTML）
    if weights_file.stat().st_size < 1000:
        return False
    return True


class BrailleDetector:
    """
    盲文 Cell 检测器

    封装 AngelinaReader 的 RetinaNet 模型（BrailleInference），
    提供统一的检测接口。

    AngelinaReader 的 BrailleInference.run() 返回:
    - boxes: [[x1,y1,x2,y2], ...] 检测框
    - labels: [int, ...] 盲文 cell 类别 (0-63)
    - scores: [float, ...] 置信度
    - lines: 按行组织的字符对象列表
    - text: 识别出的文本（按语言解码后）
    - braille: Unicode 盲文字符串
    """

    def __init__(self, model_path: Optional[str] = None, device: str = "auto",
                 inference_width: int = 1024, verbose: int = 0):
        """
        初始化检测器

        Args:
            model_path: 预训练权重路径。None 时使用默认路径
            device: 推理设备。"auto" 自动选择 CUDA/CPU，
                    也可指定 "cuda:0" 或 "cpu"
            inference_width: 推理时的图像宽度（AngelinaReader 默认 1024）
            verbose: 日志详细级别 (0=安静, 1=基本, 2=详细)
        """
        _setup_angelina_path()

        self.verbose = verbose

        # 确定设备
        if device == "auto":
            try:
                import torch
                self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self.device = "cpu"
        else:
            self.device = device

        # 确定模型权重路径
        if model_path:
            self.model_path = model_path
        else:
            self.model_path = str(ANGELINA_ROOT / "weights" / "model.t7")

        self.inference_width = inference_width
        self._recognizer = None

        # 立即加载模型
        self._load_model()

    def _load_model(self):
        """
        加载 AngelinaReader 的 BrailleInference 模型

        需要的文件:
        - external/AngelinaReader/weights/model.t7 (模型权重)
        - external/AngelinaReader/weights/param.txt (模型参数)
        """
        params_fn = str(ANGELINA_ROOT / "weights" / "param.txt")
        model_weights_fn = self.model_path

        if not Path(params_fn).exists():
            raise FileNotFoundError(
                f"模型参数文件不存在: {params_fn}\n"
                "请先克隆 AngelinaReader: git clone --recursive "
                "https://github.com/IlyaOvodov/AngelinaReader.git external/AngelinaReader"
            )

        if not Path(model_weights_fn).exists():
            raise FileNotFoundError(
                f"模型权重文件不存在: {model_weights_fn}\n"
                "请下载模型权重到 external/AngelinaReader/weights/model.t7\n"
                "参见 INTEGRATION_GUIDE.md"
            )

        # 检查权重文件大小（真实模型约几十MB，404页面只有几百字节）
        weight_size = Path(model_weights_fn).stat().st_size
        if weight_size < 10000:
            raise ValueError(
                f"模型权重文件异常 ({weight_size} bytes)，可能不是有效的模型文件。\n"
                "请重新下载模型权重。"
            )

        # 导入并实例化 BrailleInference
        try:
            from model.infer_retinanet import BrailleInference
        except ImportError as e:
            raise ImportError(
                f"无法导入 AngelinaReader 模块: {e}\n"
                "请确保已安装依赖: pip install torch torchvision pillow albumentations\n"
                "以及 OvoTools: pip install -e git+https://github.com/IlyaOvodov/OvoTools.git@asi#egg=OvoTools"
            ) from e

        logger.info(f"加载 AngelinaReader 模型: {model_weights_fn}")
        logger.info(f"设备: {self.device}")

        self._recognizer = BrailleInference(
            params_fn=params_fn,
            model_weights_fn=model_weights_fn,
            create_script=None,  # 不创建 TorchScript
            verbose=self.verbose,
            inference_width=self.inference_width,
            device=self.device,
        )

        logger.info("AngelinaReader 模型加载完成")

    def detect(self, image: np.ndarray) -> List[Dict]:
        """
        检测盲文 cell

        Args:
            image: BGR 格式的 OpenCV 图像 (H, W, 3) 或灰度图 (H, W)

        Returns:
            检测结果列表，每个元素包含:
            {
                'bbox': [x1, y1, x2, y2],   # 左上角和右下角坐标
                'label': int,                # 盲文 cell 类别 (0-63)
                'confidence': float,         # 置信度 (0.0-1.0)
                'center': (cx, cy)           # cell 中心坐标
            }
        """
        if self._recognizer is None:
            raise RuntimeError("模型未加载")

        import PIL.Image

        # OpenCV BGR → PIL RGB
        if len(image.shape) == 2:
            pil_image = PIL.Image.fromarray(image)
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = PIL.Image.fromarray(rgb)

        # 调用 AngelinaReader 推理
        # lang 参数不影响检测（检测是语言无关的），只影响后处理的文本解码
        # 我们只需要 boxes/labels/scores，不需要 text 解码
        result = self._recognizer.run(
            pil_image,
            lang="RU",  # 检测阶段语言无关
            draw_refined=self._recognizer.DRAW_NONE,
            find_orientation=False,  # 我们已在预处理中处理方向
            process_2_sides=False,
            align_results=True,
            repeat_on_aligned=True,
        )

        if result is None:
            logger.warning("AngelinaReader 返回 None")
            return []

        return self._convert_results(result)

    def detect_double_sided(self, image: np.ndarray) -> Tuple[List[Dict], List[Dict]]:
        """
        检测双面盲文（正面 + 背面）

        利用 AngelinaReader 的 process_2_sides 参数，一次推理同时检测正反面。
        AngelinaReader 内部实现: 对图像做 -img + 水平翻转 来检测背面。

        Args:
            image: BGR 格式的 OpenCV 图像

        Returns:
            (recto_cells, verso_cells): 正面和背面的检测结果
        """
        if self._recognizer is None:
            raise RuntimeError("模型未加载")

        import PIL.Image

        if len(image.shape) == 2:
            pil_image = PIL.Image.fromarray(image)
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = PIL.Image.fromarray(rgb)

        result = self._recognizer.run(
            pil_image,
            lang="RU",
            draw_refined=self._recognizer.DRAW_NONE,
            find_orientation=False,
            process_2_sides=True,  # 启用双面检测
            align_results=True,
            repeat_on_aligned=False,  # 双面模式不支持 repeat_on_aligned
        )

        if result is None:
            return [], []

        recto = self._convert_results(result, reverse=False)
        verso = self._convert_results(result, reverse=True)

        return recto, verso

    def _convert_results(self, result: dict, reverse: bool = False) -> List[Dict]:
        """
        将 AngelinaReader 的输出转为我们的标准格式

        Args:
            result: AngelinaReader run() 的返回字典
            reverse: True 时取背面结果 (key 带 '.rev' 后缀)

        Returns:
            标准检测结果列表
        """
        suff = ".rev" if reverse else ""
        boxes_key = f"boxes{suff}"
        labels_key = f"labels{suff}"
        scores_key = f"scores{suff}"

        boxes = result.get(boxes_key, [])
        labels = result.get(labels_key, [])
        scores = result.get(scores_key, [])

        if not boxes:
            return []

        detections = []
        for i in range(len(boxes)):
            box = boxes[i]
            x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
            label = labels[i] if i < len(labels) else 0
            score = scores[i] if i < len(scores) else 0.0

            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "label": int(label),
                "confidence": float(score),
                "center": (cx, cy),
            })

        return detections


class DummyDetector:
    """
    用于测试的虚拟检测器

    返回固定的检测结果，用于在没有真实模型时测试下游流程。
    不继承 BrailleDetector 以避免触发模型加载。
    """

    def __init__(self):
        """初始化虚拟检测器（不加载模型）"""
        self.device = "cpu"
        self.model_path = "dummy"
        logger.info("使用模拟检测器（仅用于测试链路）")

    def detect(self, image: np.ndarray) -> List[Dict]:
        """
        返回固定的模拟检测结果

        模拟一行3个盲文 cell
        """
        h, w = image.shape[:2]

        cell_width = 20
        cell_height = 30
        spacing = 10

        y_center = h // 2
        x_start = w // 4

        results = []
        for i in range(3):
            x_center = x_start + i * (cell_width + spacing)

            x1 = x_center - cell_width // 2
            y1 = y_center - cell_height // 2
            x2 = x_center + cell_width // 2
            y2 = y_center + cell_height // 2

            results.append({
                "bbox": [x1, y1, x2, y2],
                "label": i * 10,
                "confidence": 0.95 - i * 0.05,
                "center": (x_center, y_center),
            })

        return results

    def detect_double_sided(self, image: np.ndarray) -> Tuple[List[Dict], List[Dict]]:
        """双面检测：正面正常检测，背面翻转后检测"""
        recto = self.detect(image)

        # 模拟背面
        inverted = 255 - image
        flipped = cv2.flip(inverted, 1)
        verso_raw = self.detect(flipped)

        # 镜像坐标
        w = image.shape[1]
        verso = []
        for det in verso_raw:
            x1, y1, x2, y2 = det["bbox"]
            cx, cy = det["center"]
            verso.append({
                "bbox": [w - x2, y1, w - x1, y2],
                "label": det["label"],
                "confidence": det["confidence"],
                "center": (w - cx, cy),
            })

        return recto, verso


def check_model_status() -> dict:
    """
    检查 AngelinaReader 模型的安装状态

    Returns:
        状态字典，包含各项检查结果
    """
    status = {
        "angelina_cloned": ANGELINA_ROOT.exists(),
        "params_file": (ANGELINA_ROOT / "weights" / "param.txt").exists(),
        "weights_file": (ANGELINA_ROOT / "weights" / "model.t7").exists(),
        "weights_valid": False,
        "torch_available": False,
        "ovotools_available": False,
        "ready": False,
    }

    # 检查权重文件有效性
    weights_path = ANGELINA_ROOT / "weights" / "model.t7"
    if weights_path.exists():
        status["weights_valid"] = weights_path.stat().st_size > 10000
        status["weights_size_mb"] = weights_path.stat().st_size / (1024 * 1024)

    # 检查 PyTorch
    try:
        import torch
        status["torch_available"] = True
        status["torch_version"] = torch.__version__
        status["cuda_available"] = torch.cuda.is_available()
    except ImportError:
        pass

    # 检查 OvoTools
    try:
        _setup_angelina_path()
        from ovotools.params import AttrDict
        status["ovotools_available"] = True
    except ImportError:
        pass

    status["ready"] = all([
        status["angelina_cloned"],
        status["params_file"],
        status["weights_valid"],
        status["torch_available"],
        status["ovotools_available"],
    ])

    return status


if __name__ == "__main__":
    print("=== AngelinaReader 集成状态检查 ===\n")

    status = check_model_status()

    checks = [
        ("AngelinaReader 已克隆", status["angelina_cloned"]),
        ("param.txt 存在", status["params_file"]),
        ("model.t7 存在", status["weights_file"]),
        ("model.t7 有效", status["weights_valid"]),
        ("PyTorch 可用", status["torch_available"]),
        ("OvoTools 可用", status["ovotools_available"]),
    ]

    for name, ok in checks:
        icon = "OK" if ok else "MISSING"
        print(f"  [{icon:>7}] {name}")

    if status.get("torch_version"):
        print(f"\n  PyTorch: {status['torch_version']}")
    if status.get("cuda_available"):
        print(f"  CUDA: {'可用' if status['cuda_available'] else '不可用'}")
    if status.get("weights_size_mb"):
        print(f"  模型大小: {status['weights_size_mb']:.1f} MB")

    print(f"\n  总体状态: {'就绪' if status['ready'] else '未就绪'}")

    if not status["ready"]:
        print("\n--- 缺少项修复指南 ---")
        if not status["angelina_cloned"]:
            print("  1. 克隆仓库:")
            print("     git clone --recursive https://github.com/IlyaOvodov/AngelinaReader.git external/AngelinaReader")
        if not status["weights_valid"]:
            print("  2. 下载模型权重到 external/AngelinaReader/weights/model.t7")
            print("     (原始链接已失效，需从其他途径获取)")
        if not status["torch_available"]:
            print("  3. 安装 PyTorch:")
            print("     pip install torch torchvision")
        if not status["ovotools_available"]:
            print("  4. 安装 OvoTools:")
            print("     pip install -e git+https://github.com/IlyaOvodov/OvoTools.git@asi#egg=OvoTools")

    # 测试 DummyDetector
    print("\n=== DummyDetector 测试 ===\n")
    detector = DummyDetector()
    test_image = np.ones((600, 800, 3), dtype=np.uint8) * 200

    results = detector.detect(test_image)
    print(f"检测到 {len(results)} 个 cell:")
    for i, det in enumerate(results):
        print(f"  Cell {i}: bbox={det['bbox']}, label={det['label']}, conf={det['confidence']:.2f}")

    recto, verso = detector.detect_double_sided(test_image)
    print(f"\n双面检测: 正面 {len(recto)} 个, 背面 {len(verso)} 个")

    print("\nDummyDetector 测试通过!")
