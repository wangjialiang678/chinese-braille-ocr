"""测试盲文解码和拼音转汉字模块"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from braille_ocr.braille_tables import (
    cell_to_unicode,
    unicode_to_cell,
    dots_to_cell,
    CELL_TO_INITIAL,
    CELL_TO_FINAL,
    INITIAL_DOTS,
    FINAL_DOTS,
)
from braille_ocr.decoder import BrailleDecoder
from braille_ocr.chinese_converter import ChineseConverter


# ============================================================
# braille_tables 测试
# ============================================================

class TestBrailleTables:

    def test_cell_to_unicode_range(self):
        """0-63 映射到 U+2800-U+283F"""
        assert cell_to_unicode(0) == "\u2800"   # ⠀ (空白)
        assert cell_to_unicode(1) == "\u2801"   # ⠁ (点1)
        assert cell_to_unicode(63) == "\u283F"  # ⠿ (全点)

    def test_cell_to_unicode_invalid(self):
        with pytest.raises(ValueError):
            cell_to_unicode(-1)
        with pytest.raises(ValueError):
            cell_to_unicode(64)

    def test_unicode_to_cell_roundtrip(self):
        """编码-解码往返"""
        for v in range(64):
            char = cell_to_unicode(v)
            assert unicode_to_cell(char) == v

    def test_dots_to_cell(self):
        """点位编号 → 6-bit"""
        assert dots_to_cell((1,)) == 1        # bit0
        assert dots_to_cell((2,)) == 2        # bit1
        assert dots_to_cell((1, 2)) == 3      # bit0 + bit1
        assert dots_to_cell((1, 2, 3)) == 7   # bit0-2
        assert dots_to_cell((4,)) == 8        # bit3
        assert dots_to_cell((1, 2, 3, 4, 5, 6)) == 63  # 全点

    def test_initial_table_count(self):
        """声母表应该有 23 个"""
        assert len(INITIAL_DOTS) == 23

    def test_initial_reverse_mapping(self):
        """声母反向映射正确"""
        for pinyin, dots in INITIAL_DOTS.items():
            val = dots_to_cell(dots)
            assert val in CELL_TO_INITIAL
            assert CELL_TO_INITIAL[val] == pinyin

    def test_common_initials(self):
        """常用声母编码正确"""
        # b = 点1,2 = bit0+bit1 = 3
        assert dots_to_cell(INITIAL_DOTS["b"]) == 3
        # l = 点1,2,3 = bit0+bit1+bit2 = 7
        assert dots_to_cell(INITIAL_DOTS["l"]) == 7


# ============================================================
# BrailleDecoder 测试
# ============================================================

class TestBrailleDecoder:

    def setup_method(self):
        self.decoder = BrailleDecoder()

    def test_cells_to_braille_string(self):
        result = self.decoder.cells_to_braille_string([0, 1, 63])
        assert result == "\u2800\u2801\u283F"

    def test_cells_to_braille_string_empty(self):
        assert self.decoder.cells_to_braille_string([]) == ""

    def test_decode_empty(self):
        assert self.decoder.decode([]) == ""

    def test_decode_simple_syllable(self):
        """b(3) + a(1) → 'ba'"""
        result = self.decoder.decode([3, 1])
        assert result == "ba"

    def test_decode_zero_initial(self):
        """无声母: 只有韵母 a(1)"""
        result = self.decoder.decode([1])
        assert result == "a"

    def test_decode_skips_blank(self):
        """空白 cell (0) 作为分隔"""
        result = self.decoder.decode([3, 1, 0, 3, 1])
        assert "ba" in result

    def test_decode_row(self):
        result = self.decoder.decode_row([3, 1])
        assert result == "ba"

    def test_decode_rows(self):
        result = self.decoder.decode_rows([[3, 1], [7, 1]])
        lines = result.split("\n")
        assert len(lines) == 2


# ============================================================
# ChineseConverter 测试
# ============================================================

class TestChineseConverter:

    def setup_method(self):
        self.converter = ChineseConverter()

    def test_convert_empty(self):
        assert self.converter.convert("") == ""

    def test_convert_zhongguo(self):
        """中国 应该能正确转换"""
        result = self.converter.convert("zhong guo")
        assert "中" in result or "国" in result

    def test_convert_multiline(self):
        """多行转换"""
        result = self.converter.convert("zhong guo\nren min")
        lines = result.split("\n")
        assert len(lines) == 2

    def test_convert_with_candidates(self):
        """候选列表"""
        candidates = self.converter.convert_with_candidates("zhong guo")
        assert len(candidates) > 0
        assert isinstance(candidates[0], tuple)
        assert len(candidates[0]) == 2  # (text, score)

    def test_parse_syllables(self):
        syllables = self.converter._parse_syllables("zhong guo ren min")
        assert syllables == ["zhong", "guo", "ren", "min"]

    def test_parse_syllables_cleanup(self):
        """清理非字母字符"""
        syllables = self.converter._parse_syllables("zhong, guo! 123")
        assert "zhong" in syllables
        assert "guo" in syllables


# ============================================================
# 集成测试
# ============================================================

class TestIntegration:

    def test_decode_then_convert(self):
        """解码 + 转换的完整链路"""
        decoder = BrailleDecoder()
        converter = ChineseConverter()

        # b(3) + a(1) = "ba"
        pinyin = decoder.decode([3, 1])
        assert pinyin == "ba"

        # "ba" → 汉字
        hanzi = converter.convert(pinyin)
        assert len(hanzi) > 0

    def test_cells_to_braille_to_text(self):
        """cell → unicode → 文本 的完整链路"""
        decoder = BrailleDecoder()
        cells = [3, 1]  # ba

        braille_str = decoder.cells_to_braille_string(cells)
        assert len(braille_str) == 2
        assert all(0x2800 <= ord(c) <= 0x283F for c in braille_str)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
