"""
mT5 盲文→中文翻译器

使用 Violet-yo/mt5-small-ft-Chinese-Braille 模型，
将 Unicode 盲文字符串直接翻译为中文文本。
替代 decoder.py + chinese_converter.py 的两步转换。
"""

import logging
from typing import List

logger = logging.getLogger(__name__)

DEFAULT_MT5_MODEL = "Violet-yo/mt5-small-ft-Chinese-Braille"


class MT5BrailleTranslator:
    """mT5 盲文→中文翻译器

    输入: Unicode 盲文字符串（如 "⠓⠶⠞⠼ ⠚⠴⠺"）
    输出: 中文文本（如 "黄腾 认为"）

    模型在首次 translate() 调用时懒加载。
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MT5_MODEL,
        device: str = "auto",
        max_input_length: int = 280,
        max_output_length: int = 300,
        num_beams: int = 5,
    ):
        self.model_id = model_id
        self.max_input_length = max_input_length
        self.max_output_length = max_output_length
        self.num_beams = num_beams
        self._model = None
        self._tokenizer = None

        if device == "auto":
            try:
                import torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self.device = "cpu"
        else:
            self.device = device

    def _ensure_model(self):
        """懒加载：首次使用时下载并加载模型和 tokenizer。"""
        if self._model is not None:
            return
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError:
            raise ImportError(
                "transformers 未安装。请运行: pip install transformers sentencepiece"
            )

        logger.info("加载 mT5 盲文翻译模型: %s ...", self.model_id)

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            use_fast=False,  # 必须！自定义盲文 token 不兼容 FastTokenizer
        )
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id)
        self._model.to(self.device)
        self._model.eval()

        logger.info("mT5 模型加载完成，设备: %s", self.device)

    def translate(self, braille_unicode: str) -> str:
        """将 Unicode 盲文字符串翻译为中文。

        Args:
            braille_unicode: Unicode 盲文字符串

        Returns:
            中文文本
        """
        if not braille_unicode or not braille_unicode.strip():
            return ""

        self._ensure_model()
        import torch

        inputs = self._tokenizer(
            braille_unicode,
            return_tensors="pt",
            max_length=self.max_input_length,
            padding=True,
            truncation=True,
        ).to(self.device)

        with torch.no_grad():
            output_ids = self._model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=self.max_output_length,
                num_beams=self.num_beams,
            )

        text = self._tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return text.strip()

    def translate_lines(self, braille_lines: List[str]) -> str:
        """翻译多行盲文，以换行符连接。

        Args:
            braille_lines: Unicode 盲文字符串列表

        Returns:
            翻译后的中文文本，行间以换行符分隔
        """
        results = [self.translate(line) for line in braille_lines if line.strip()]
        return "\n".join(results)
