"""
YOLOv8 盲文检测器

基于 snoop2head/yolov8m-braille 模型，提供与 BrailleDetector / DummyDetector
相同的 detect() 接口。首次调用时自动从 HuggingFace 下载模型。
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

from .braille_map import binary_class_to_cell_label

logger = logging.getLogger(__name__)

DEFAULT_YOLO_MODEL = "snoop2head/yolov8m-braille"


class YOLOBrailleDetector:
    """YOLOv8 盲文检测器

    接口与 BrailleDetector / DummyDetector 一致：
        detect(image) -> List[Dict]
        detect_double_sided(image) -> Tuple[List[Dict], List[Dict]]

    模型在首次 detect() 调用时懒加载。
    """

    def __init__(
        self,
        model_id: str = DEFAULT_YOLO_MODEL,
        device: str = "auto",
        conf_threshold: float = 0.15,
        iou_threshold: float = 0.45,
    ):
        self.model_id = model_id
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self._model = None
        self._class_to_label: Dict[int, int] = {}

        if device == "auto":
            try:
                import torch
                self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self.device = "cpu"
        else:
            self.device = device

    def _ensure_model(self):
        """懒加载：首次使用时下载并加载模型。"""
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError(
                "ultralytics 未安装。请运行: pip install ultralytics"
            )

        logger.info("加载 YOLOv8 盲文检测模型: %s ...", self.model_id)
        self._model = YOLO(self.model_id)

        # 构建类名 → cell label 查找表
        for idx, name in self._model.names.items():
            self._class_to_label[idx] = binary_class_to_cell_label(name)

        logger.info(
            "YOLOv8 模型加载完成，%d 个类别，设备: %s",
            len(self._model.names),
            self.device,
        )

    def detect(self, image: np.ndarray) -> List[Dict]:
        """检测盲文字符。

        Args:
            image: BGR 或灰度 numpy 图像

        Returns:
            检测结果列表，每项包含 bbox/label/confidence/center
        """
        self._ensure_model()

        results = self._model.predict(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
            max_det=1000,
        )

        if not results:
            return []
        return self._convert_results(results[0].boxes)

    def detect_double_sided(
        self, image: np.ndarray
    ) -> Tuple[List[Dict], List[Dict]]:
        """双面盲文检测：正面 + 反色翻转检测背面。

        Returns:
            (recto_detections, verso_detections)
        """
        import cv2

        recto = self.detect(image)

        # 背面：反色 + 水平翻转
        inverted = 255 - image
        flipped = cv2.flip(inverted, 1)
        verso_raw = self.detect(flipped)

        # 将背面坐标镜像回原图坐标系
        w = image.shape[1]
        verso = []
        for det in verso_raw:
            x1, y1, x2, y2 = det["bbox"]
            verso.append({
                "bbox": [w - x2, y1, w - x1, y2],
                "label": det["label"],
                "confidence": det["confidence"],
                "center": (w - det["center"][0], det["center"][1]),
            })

        return recto, verso

    def _convert_results(self, boxes) -> List[Dict]:
        """将 ultralytics Boxes 转换为标准检测格式。"""
        detections = []
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)

        for i in range(len(xyxy)):
            x1, y1, x2, y2 = xyxy[i]
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            label = self._class_to_label.get(int(classes[i]), 0)

            detections.append({
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "label": int(label),
                "confidence": float(confs[i]),
                "center": (float(cx), float(cy)),
            })

        return detections
