"""
盲文解码模块

将 6-bit cell 序列解码为拼音文本。

解码策略:
1. 优先使用 liblouis 回译 (如果可用)
2. 回退到基于规则的解码器

输出: 拼音文本 (空格分隔), 供 ChineseConverter 转为汉字
"""

import logging
from typing import List, Optional

from .braille_tables import (
    BRAILLE_BASE,
    CELL_TO_INITIAL,
    CELL_TO_FINAL,
    INITIAL_CELLS,
    cell_to_unicode,
)

logger = logging.getLogger(__name__)

# 尝试导入 liblouis
_louis = None
try:
    import louis as _louis
    logger.info(f"liblouis 已加载, 版本: {_louis.version()}")
except ImportError:
    logger.warning("liblouis 未安装, 将使用规则解码器 (pip install louis)")


class BrailleDecoder:
    """中文盲文解码器"""

    def __init__(self, table: str = "zhcn-cbs.ctb", use_liblouis: bool = True):
        """
        Args:
            table: liblouis 盲文表名 (默认: 中国通用盲文方案)
            use_liblouis: 是否尝试使用 liblouis
        """
        self.table = table
        self.use_liblouis = use_liblouis and (_louis is not None)

        if self.use_liblouis:
            # 验证盲文表是否可用
            try:
                _louis.backTranslateString([self.table], "⠁", 0)
                logger.info(f"liblouis 盲文表 '{self.table}' 可用")
            except Exception as e:
                logger.warning(f"liblouis 盲文表 '{self.table}' 不可用: {e}")
                self.use_liblouis = False

    def cells_to_braille_string(self, cells: List[int]) -> str:
        """
        cell 序列 → Unicode 盲文字符串

        Args:
            cells: 6-bit 编码列表 (每个 0-63)

        Returns:
            Unicode 盲文字符串
        """
        return "".join(cell_to_unicode(c) for c in cells)

    def decode(self, cells: List[int]) -> str:
        """
        解码 cell 序列为拼音文本

        Args:
            cells: 6-bit 编码列表

        Returns:
            空格分隔的拼音字符串, 如 "zhong guo"
        """
        if not cells:
            return ""

        # 策略1: liblouis 回译
        if self.use_liblouis:
            result = self._decode_liblouis(cells)
            if result:
                return result

        # 策略2: 规则解码
        return self._decode_rules(cells)

    def _decode_liblouis(self, cells: List[int]) -> Optional[str]:
        """使用 liblouis 回译"""
        try:
            braille_str = self.cells_to_braille_string(cells)
            text = _louis.backTranslateString([self.table], braille_str, 0)
            if text and text.strip():
                logger.debug(f"liblouis 解码: {braille_str} → {text}")
                return text.strip()
        except Exception as e:
            logger.warning(f"liblouis 解码失败: {e}")
        return None

    def _decode_rules(self, cells: List[int]) -> str:
        """
        基于规则的解码器

        简化版状态机:
        - 遇到声母 cell → 开始新音节, 记录声母
        - 遇到韵母 cell → 完成当前音节
        - 声调 cell → 附加到当前音节 (MVP 忽略声调)
        """
        syllables = []
        i = 0
        current_initial = ""

        while i < len(cells):
            val = cells[i]

            # 空白 cell (值=0) 作为分隔
            if val == 0:
                i += 1
                continue

            # 判断是声母还是韵母
            if val in INITIAL_CELLS:
                # 如果之前有未完成的声母, 作为零韵母音节
                if current_initial:
                    syllables.append(current_initial)
                current_initial = CELL_TO_INITIAL[val]
                i += 1
                continue

            if val in CELL_TO_FINAL:
                # 韵母: 与声母组合成完整音节
                final = CELL_TO_FINAL[val]
                syllable = current_initial + final
                syllables.append(syllable)
                current_initial = ""
                i += 1
                continue

            # 未识别的 cell: 尝试查找, 否则跳过
            # 可能是声调标记或标点, MVP 阶段先跳过
            logger.debug(f"未识别 cell: {val} (0x{val:02X})")
            if current_initial:
                syllables.append(current_initial)
                current_initial = ""
            i += 1

        # 处理末尾残余
        if current_initial:
            syllables.append(current_initial)

        return " ".join(syllables)

    def decode_row(self, row: List[int]) -> str:
        """解码单行 cell 序列"""
        return self.decode(row)

    def decode_rows(self, rows: List[List[int]]) -> str:
        """
        解码多行 cell 序列, 行间用换行分隔

        Args:
            rows: 二维 cell 列表 [[row1_cells], [row2_cells], ...]

        Returns:
            多行拼音文本
        """
        lines = [self.decode(row) for row in rows]
        return "\n".join(lines)
