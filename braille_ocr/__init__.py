"""中文盲文 OCR 识别与转换系统 - MVP"""

__version__ = "0.1.0"

# 导出主要类和函数
from .preprocess import BraillePreprocessor
from .decoder import BrailleDecoder
from .chinese_converter import ChineseConverter
from .braille_tables import cell_to_unicode, unicode_to_cell, dots_to_cell
from .utils import (
    load_image,
    save_image,
    resize_keep_aspect,
    visualize_detections,
    visualize_pipeline_steps,
    print_image_info,
    get_image_stats,
)

__all__ = [
    "BraillePreprocessor",
    "BrailleDecoder",
    "ChineseConverter",
    "cell_to_unicode",
    "unicode_to_cell",
    "dots_to_cell",
    "load_image",
    "save_image",
    "resize_keep_aspect",
    "visualize_detections",
    "visualize_pipeline_steps",
    "print_image_info",
    "get_image_stats",
]
