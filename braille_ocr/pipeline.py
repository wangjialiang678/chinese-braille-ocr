"""
端到端盲文 OCR 流水线

流程：图片 → 预处理 → 点检测 → 栅格恢复 → 盲文解码 → 汉字生成
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .preprocess import BraillePreprocessor
from .decoder import BrailleDecoder
from .chinese_converter import ChineseConverter
from .utils import load_image, save_image, visualize_detections

logger = logging.getLogger(__name__)


@dataclass
class OCRResult:
    """OCR 识别结果"""
    chinese_text: str                       # 最终汉字文本
    pinyin_text: str = ""                   # 中间拼音序列
    braille_unicode: str = ""               # 盲文 Unicode 序列
    cells: List[List[int]] = field(default_factory=list)  # 按行排列的 cell 序列
    num_cells: int = 0                      # 检测到的 cell 数量
    avg_confidence: float = 0.0             # 平均检测置信度
    detections: List[Dict] = field(default_factory=list)  # 原始检测结果
    pipeline_steps: Dict[str, np.ndarray] = field(default_factory=dict)  # 每步的中间图像


class BrailleOCRPipeline:
    """中文盲文 OCR 端到端流水线"""

    def __init__(self,
                 model_path: Optional[str] = None,
                 use_double_sided: bool = True,
                 clahe_clip_limit: float = 3.0,
                 denoise_strength: int = 15):
        """
        Args:
            model_path: AngelinaReader 模型权重路径
            use_double_sided: 是否启用双面盲文分离（翻转trick）
            clahe_clip_limit: CLAHE 对比度增强参数
            denoise_strength: 去噪强度
        """
        self.use_double_sided = use_double_sided

        # 初始化各模块
        logger.info("初始化预处理器...")
        self.preprocessor = BraillePreprocessor(
            clahe_clip_limit=clahe_clip_limit,
            denoise_strength=denoise_strength,
        )

        logger.info("初始化盲文检测器...")
        self._init_detector(model_path)

        logger.info("初始化盲文解码器...")
        self.decoder = BrailleDecoder()

        logger.info("初始化汉字转换器...")
        self.converter = ChineseConverter()

        logger.info("流水线初始化完成。")

    def _init_detector(self, model_path: Optional[str]):
        """延迟导入检测器，避免 import 时就要求 AngelinaReader"""
        try:
            from .detector import BrailleDetector, _check_angelina_available
            if not _check_angelina_available():
                raise RuntimeError("AngelinaReader 模型不可用（未克隆或权重缺失）")
            self.detector = BrailleDetector(model_path=model_path)
            logger.info("已加载真实检测器 (AngelinaReader)")
        except Exception as e:
            logger.warning(f"真实检测器不可用: {e}")
            try:
                from .detector import DummyDetector
                self.detector = DummyDetector()
                logger.warning("已回退到模拟检测器（仅用于测试链路）")
            except ImportError:
                self.detector = None
                logger.warning("检测器完全不可用")

    def recognize(self, image_path: str, save_steps: bool = False) -> OCRResult:
        """
        端到端识别

        Args:
            image_path: 输入图片路径
            save_steps: 是否保存每步中间结果（用于可视化/调试）

        Returns:
            OCRResult
        """
        result = OCRResult(chinese_text="")
        steps = {}

        # Step 1: 加载图片
        logger.info(f"加载图片: {image_path}")
        image = load_image(image_path)
        if image is None:
            raise FileNotFoundError(f"无法加载图片: {image_path}")
        steps["01_原图"] = image.copy()

        # Step 2: 预处理
        logger.info("预处理...")
        processed = self.preprocessor.process(image)
        steps["02_预处理后"] = processed.copy()

        # Step 3: 盲文点检测
        logger.info("检测盲文点...")
        if self.detector is not None:
            if self.use_double_sided:
                recto, verso = self.detector.detect_double_sided(processed)
                detections = recto  # 只取正面
                logger.info(f"正面检测到 {len(recto)} 个 cell，背面 {len(verso)} 个")
            else:
                detections = self.detector.detect(processed)
                logger.info(f"检测到 {len(detections)} 个 cell")
        else:
            logger.warning("检测器不可用，使用空结果")
            detections = []

        result.detections = detections

        if detections:
            result.avg_confidence = sum(
                d.get("confidence", 0) for d in detections
            ) / len(detections)

        # 可视化检测结果
        if save_steps:
            vis = visualize_detections(image.copy(), detections)
            steps["03_检测结果"] = vis

        # Step 4: 栅格恢复 → cell 序列
        logger.info("栅格恢复...")
        cells_by_row = self._recover_grid(detections)
        result.cells = cells_by_row
        result.num_cells = sum(len(row) for row in cells_by_row)

        # Step 5: 盲文解码
        logger.info("盲文解码...")
        flat_cells = [cell for row in cells_by_row for cell in row]
        braille_str = self.decoder.cells_to_braille_string(flat_cells)
        result.braille_unicode = braille_str

        decoded_text = self.decoder.decode(flat_cells)
        result.pinyin_text = decoded_text

        # Step 6: 拼音 → 汉字
        logger.info("拼音转汉字...")
        chinese_text = self.converter.convert(decoded_text)
        result.chinese_text = chinese_text

        if save_steps:
            result.pipeline_steps = steps

        logger.info(f"识别完成: {len(result.chinese_text)} 个汉字")
        return result

    def _recover_grid(self, detections: List[Dict]) -> List[List[int]]:
        """
        从检测结果恢复栅格，输出按行排列的 cell 序列

        简化版：按 y 坐标聚类分行，行内按 x 排序
        """
        if not detections:
            return []

        # 提取中心坐标和标签
        items = []
        for d in detections:
            bbox = d.get("bbox", [0, 0, 0, 0])
            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2
            label = d.get("label", 0)
            items.append((cx, cy, label))

        # 按 y 聚类分行（简单方法：排序后按间距断开）
        items.sort(key=lambda x: x[1])  # 按 y 排序

        rows = []
        current_row = [items[0]]

        for i in range(1, len(items)):
            # 如果 y 差距超过阈值，认为是新行
            y_diff = items[i][1] - items[i - 1][1]
            # 阈值：使用检测框高度的中位数
            threshold = self._estimate_row_height(detections) * 0.5
            if threshold == 0:
                threshold = 20  # 默认值

            if y_diff > threshold:
                rows.append(current_row)
                current_row = [items[i]]
            else:
                current_row.append(items[i])

        rows.append(current_row)

        # 每行按 x 排序，提取 label
        result = []
        for row in rows:
            row.sort(key=lambda x: x[0])  # 按 x 排序
            result.append([item[2] for item in row])

        return result

    def _estimate_row_height(self, detections: List[Dict]) -> float:
        """估计行高（检测框高度的中位数）"""
        heights = []
        for d in detections:
            bbox = d.get("bbox", [0, 0, 0, 0])
            h = bbox[3] - bbox[1]
            if h > 0:
                heights.append(h)
        if heights:
            heights.sort()
            return heights[len(heights) // 2]
        return 0
