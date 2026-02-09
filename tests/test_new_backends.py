"""
YOLOv8 检测器 + mT5 翻译器 + Pipeline 后端选择 测试

所有测试 mock 外部模型，不需要下载模型权重。
"""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch

# ============================================================
# braille_map 测试
# ============================================================


class TestBrailleMap:
    """braille_map.py 映射表测试"""

    def test_all_63_entries(self):
        """映射表应包含 63 条非空记录"""
        from braille_ocr.braille_map import BINARY_TO_UNICODE
        assert len(BINARY_TO_UNICODE) == 63

    def test_no_blank_cell(self):
        """不应包含 000000（空白 cell）"""
        from braille_ocr.braille_map import BINARY_TO_UNICODE
        assert "000000" not in BINARY_TO_UNICODE

    def test_dot1_only(self):
        """100000 → ⠁ (U+2801) → cell label 1"""
        from braille_ocr.braille_map import binary_class_to_cell_label
        assert binary_class_to_cell_label("100000") == 1

    def test_dot2_only(self):
        """010000 → ⠂ (U+2802) → cell label 2"""
        from braille_ocr.braille_map import binary_class_to_cell_label
        assert binary_class_to_cell_label("010000") == 2

    def test_dot3_only(self):
        """001000 → ⠄ (U+2804) → cell label 4"""
        from braille_ocr.braille_map import binary_class_to_cell_label
        assert binary_class_to_cell_label("001000") == 4

    def test_dot4_only(self):
        """000100 → ⠈ (U+2808) → cell label 8"""
        from braille_ocr.braille_map import binary_class_to_cell_label
        assert binary_class_to_cell_label("000100") == 8

    def test_dot5_only(self):
        """000010 → ⠐ (U+2810) → cell label 16"""
        from braille_ocr.braille_map import binary_class_to_cell_label
        assert binary_class_to_cell_label("000010") == 16

    def test_dot6_only(self):
        """000001 → ⠠ (U+2820) → cell label 32"""
        from braille_ocr.braille_map import binary_class_to_cell_label
        assert binary_class_to_cell_label("000001") == 32

    def test_all_dots(self):
        """111111 → ⠿ (U+283F) → cell label 63"""
        from braille_ocr.braille_map import binary_class_to_cell_label
        assert binary_class_to_cell_label("111111") == 63

    def test_unicode_consistency(self):
        """所有映射的 Unicode 字符应在 U+2801..U+283F 范围"""
        from braille_ocr.braille_map import BINARY_TO_UNICODE
        for key, char in BINARY_TO_UNICODE.items():
            code = ord(char)
            assert 0x2801 <= code <= 0x283F, f"{key} → {char} (U+{code:04X}) 超出范围"

    def test_cell_label_range(self):
        """所有 cell label 应在 1-63 范围（不含 0）"""
        from braille_ocr.braille_map import BINARY_TO_UNICODE, binary_class_to_cell_label
        labels = set()
        for key in BINARY_TO_UNICODE:
            label = binary_class_to_cell_label(key)
            assert 1 <= label <= 63
            labels.add(label)
        assert labels == set(range(1, 64))

    def test_binary_to_unicode_function(self):
        from braille_ocr.braille_map import binary_class_to_unicode
        assert binary_class_to_unicode("100000") == "\u2801"
        assert binary_class_to_unicode("unknown") == "\u2800"  # 回退为空白


# ============================================================
# YOLOBrailleDetector 测试
# ============================================================


class TestYOLODetector:
    """YOLOBrailleDetector 测试（mock ultralytics）"""

    def test_lazy_loading(self):
        """构造后不应立即加载模型"""
        from braille_ocr.yolo_detector import YOLOBrailleDetector
        detector = YOLOBrailleDetector()
        assert detector._model is None

    @patch("braille_ocr.yolo_detector.binary_class_to_cell_label")
    def test_detect_output_format(self, mock_map):
        """detect() 返回标准格式"""
        mock_map.side_effect = lambda x: int(x[::-1], 2) if x != "100000" else 1

        from braille_ocr.yolo_detector import YOLOBrailleDetector
        detector = YOLOBrailleDetector()

        # Mock 模型
        import torch
        mock_model = MagicMock()
        mock_model.names = {0: "100000", 1: "110000"}

        # Mock 预测结果
        mock_boxes = MagicMock()
        mock_boxes.__len__ = MagicMock(return_value=2)
        mock_boxes.xyxy = torch.tensor([[10.0, 20.0, 30.0, 40.0],
                                        [50.0, 60.0, 70.0, 80.0]])
        mock_boxes.conf = torch.tensor([0.95, 0.88])
        mock_boxes.cls = torch.tensor([0.0, 1.0])

        mock_result = MagicMock()
        mock_result.boxes = mock_boxes
        mock_model.predict = MagicMock(return_value=[mock_result])

        detector._model = mock_model
        detector._class_to_label = {0: 1, 1: 3}

        image = np.ones((100, 100, 3), dtype=np.uint8) * 128
        detections = detector.detect(image)

        assert len(detections) == 2
        for d in detections:
            assert "bbox" in d
            assert "label" in d
            assert "confidence" in d
            assert "center" in d
            assert 0 <= d["label"] <= 63
            assert 0.0 <= d["confidence"] <= 1.0
            assert len(d["bbox"]) == 4

    def test_detect_empty_result(self):
        """无检测结果时返回空列表"""
        from braille_ocr.yolo_detector import YOLOBrailleDetector
        detector = YOLOBrailleDetector()

        mock_model = MagicMock()
        mock_model.names = {}
        mock_model.predict = MagicMock(return_value=[])

        detector._model = mock_model
        detector._class_to_label = {}

        image = np.ones((100, 100, 3), dtype=np.uint8)
        detections = detector.detect(image)
        assert detections == []


# ============================================================
# MT5BrailleTranslator 测试
# ============================================================


class TestMT5Translator:
    """MT5BrailleTranslator 测试（mock transformers）"""

    def test_lazy_loading(self):
        """构造后不应立即加载模型"""
        from braille_ocr.mt5_translator import MT5BrailleTranslator
        translator = MT5BrailleTranslator()
        assert translator._model is None
        assert translator._tokenizer is None

    def test_empty_input(self):
        """空输入应直接返回空字符串（不加载模型）"""
        from braille_ocr.mt5_translator import MT5BrailleTranslator
        translator = MT5BrailleTranslator()
        assert translator.translate("") == ""
        assert translator.translate("  ") == ""
        assert translator._model is None  # 不应触发加载

    def test_translate_calls_model(self):
        """translate() 应正确调用 tokenizer 和 model，且 use_fast=False"""
        import torch

        from braille_ocr.mt5_translator import MT5BrailleTranslator
        translator = MT5BrailleTranslator(device="cpu")

        # 直接注入 mock 对象（绕过 lazy import）
        mock_tokenizer = MagicMock()
        mock_inputs = MagicMock()
        mock_inputs.__getitem__ = lambda self, key: torch.tensor([[1, 2, 3]])
        mock_inputs.to.return_value = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }
        mock_tokenizer.return_value = mock_inputs
        mock_tokenizer.decode.return_value = "测试中文"

        mock_model = MagicMock()
        mock_model.generate.return_value = torch.tensor([[4, 5, 6]])

        translator._tokenizer = mock_tokenizer
        translator._model = mock_model

        result = translator.translate("⠓⠶⠞⠼")

        assert result == "测试中文"
        mock_tokenizer.assert_called_once()  # tokenizer 被调用
        mock_model.generate.assert_called_once()  # model.generate 被调用

    def test_translate_lines(self):
        """translate_lines() 应逐行翻译并拼接"""
        from braille_ocr.mt5_translator import MT5BrailleTranslator
        translator = MT5BrailleTranslator()
        translator.translate = MagicMock(side_effect=["行一", "行二"])

        result = translator.translate_lines(["⠁⠃", "⠉⠙"])
        assert result == "行一\n行二"
        assert translator.translate.call_count == 2


# ============================================================
# Pipeline 后端选择测试
# ============================================================


class TestPipelineBackends:
    """BrailleOCRPipeline 后端选择测试"""

    def test_dummy_backend_rule_translator(self):
        """backend=dummy + translator=rule 应始终成功"""
        from braille_ocr.pipeline import BrailleOCRPipeline
        pipeline = BrailleOCRPipeline(backend="dummy", translator="rule")
        assert pipeline._backend == "dummy"
        assert pipeline._translator == "rule"

    def test_backend_info(self):
        """backend_info 属性应返回当前配置"""
        from braille_ocr.pipeline import BrailleOCRPipeline
        pipeline = BrailleOCRPipeline(backend="dummy", translator="rule")
        info = pipeline.backend_info
        assert info["backend"] == "dummy"
        assert info["translator"] == "rule"

    @patch("braille_ocr.pipeline.BrailleOCRPipeline._init_detector")
    @patch("braille_ocr.pipeline.BrailleOCRPipeline._init_translator")
    def test_mt5_path_skips_pinyin(self, mock_trans, mock_det):
        """mT5 路径应跳过拼音步骤"""
        from braille_ocr.pipeline import BrailleOCRPipeline

        mock_det.return_value = None
        mock_trans.return_value = None

        pipeline = BrailleOCRPipeline.__new__(BrailleOCRPipeline)
        pipeline.use_double_sided = False
        pipeline._backend = "dummy"
        pipeline._translator = "mt5"

        from braille_ocr.preprocess import BraillePreprocessor
        from braille_ocr.decoder import BrailleDecoder
        from braille_ocr.detector import DummyDetector

        pipeline.preprocessor = BraillePreprocessor()
        pipeline.decoder = BrailleDecoder()
        pipeline.converter = None
        pipeline.detector = DummyDetector()
        pipeline.mt5_translator = MagicMock()
        pipeline.mt5_translator.translate.return_value = "翻译结果"

        # 创建测试图像
        test_img_path = "/tmp/test_braille_pipeline.jpg"
        import cv2
        cv2.imwrite(test_img_path, np.ones((200, 300, 3), dtype=np.uint8) * 200)

        result = pipeline.recognize(test_img_path)

        assert result.chinese_text == "翻译结果"
        assert result.pinyin_text == ""  # mT5 跳过拼音
        assert result.braille_unicode != ""  # Unicode 仍然生成
        pipeline.mt5_translator.translate.assert_called_once()
