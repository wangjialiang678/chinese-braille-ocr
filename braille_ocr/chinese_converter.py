"""
拼音 → 汉字转换模块

使用 Pinyin2Hanzi 库将拼音序列转为汉字文本。
"""

import logging
import re
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

# 尝试导入 Pinyin2Hanzi
_p2h_available = False
_dag = None
_dagParams = None

try:
    from Pinyin2Hanzi import DefaultDagParams, dag as _dag_func
    _dagParams = DefaultDagParams()
    _dag = _dag_func
    _p2h_available = True
    logger.info("Pinyin2Hanzi 已加载")
except ImportError:
    logger.warning("Pinyin2Hanzi 未安装 (pip install Pinyin2Hanzi)")


class ChineseConverter:
    """拼音 → 汉字转换器"""

    def __init__(self, top_k: int = 5):
        """
        Args:
            top_k: 返回的候选数量
        """
        self.top_k = top_k

    def convert(self, pinyin_text: str) -> str:
        """
        拼音文本 → 汉字文本 (取 top-1)

        Args:
            pinyin_text: 空格分隔的拼音, 如 "zhong guo"
                         多行用换行分隔

        Returns:
            汉字文本
        """
        if not pinyin_text or not pinyin_text.strip():
            return ""

        # 按行处理
        lines = pinyin_text.strip().split("\n")
        result_lines = []

        for line in lines:
            line = line.strip()
            if not line:
                result_lines.append("")
                continue

            # 将一行拼音分成音节列表
            syllables = self._parse_syllables(line)

            if not syllables:
                result_lines.append(line)  # 无法解析则保留原文
                continue

            # 转换
            hanzi = self._syllables_to_hanzi(syllables)
            result_lines.append(hanzi)

        return "\n".join(result_lines)

    def convert_with_candidates(self, pinyin_text: str) -> List[Tuple[str, float]]:
        """
        拼音文本 → 汉字候选列表

        Args:
            pinyin_text: 空格分隔的拼音

        Returns:
            [(汉字文本, 概率), ...] 按概率降序
        """
        syllables = self._parse_syllables(pinyin_text)
        if not syllables:
            return [(pinyin_text, 0.0)]

        return self._syllables_to_hanzi_candidates(syllables)

    def _parse_syllables(self, text: str) -> List[str]:
        """
        解析拼音文本为音节列表

        处理: "zhong guo ren min" → ["zhong", "guo", "ren", "min"]
        """
        # 清理: 只保留字母和空格
        cleaned = re.sub(r"[^a-zA-Z\s]", " ", text)
        # 按空格分割, 过滤空串
        syllables = [s.lower() for s in cleaned.split() if s.strip()]
        return syllables

    def _syllables_to_hanzi(self, syllables: List[str]) -> str:
        """
        音节列表 → 汉字 (top-1)

        对于长序列, 按合理长度分段处理 (避免 DAG 搜索空间爆炸)
        """
        if not _p2h_available:
            logger.warning("Pinyin2Hanzi 不可用, 返回拼音原文")
            return " ".join(syllables)

        # 分段处理 (每段最多 8 个音节)
        MAX_SEGMENT = 8
        result_parts = []

        for start in range(0, len(syllables), MAX_SEGMENT):
            segment = syllables[start:start + MAX_SEGMENT]
            hanzi = self._convert_segment(segment)
            result_parts.append(hanzi)

        return "".join(result_parts)

    def _convert_segment(self, syllables: List[str]) -> str:
        """转换一段拼音 (≤8 个音节)"""
        try:
            results = _dag(_dagParams, syllables, path_num=self.top_k)
            if results:
                # results[0] 是最佳结果
                best = results[0]
                # Pinyin2Hanzi 返回的是 path 对象
                return "".join(best.path)
        except Exception as e:
            logger.debug(f"DAG 转换失败 ({syllables}): {e}")

        # 回退: 逐字转换
        return self._fallback_convert(syllables)

    def _fallback_convert(self, syllables: List[str]) -> str:
        """
        逐个音节转换 (回退方案)

        每个音节独立查找最可能的汉字
        """
        result = []
        for syl in syllables:
            try:
                candidates = _dag(_dagParams, [syl], path_num=1)
                if candidates:
                    result.append(candidates[0].path[0])
                    continue
            except Exception:
                pass
            # 无法转换, 保留拼音
            result.append(syl)
        return "".join(result)

    def _syllables_to_hanzi_candidates(
        self, syllables: List[str]
    ) -> List[Tuple[str, float]]:
        """获取多个候选"""
        if not _p2h_available:
            return [(" ".join(syllables), 0.0)]

        try:
            results = _dag(_dagParams, syllables, path_num=self.top_k)
            candidates = []
            for r in results:
                text = "".join(r.path)
                score = r.score if hasattr(r, "score") else 0.0
                candidates.append((text, score))
            return candidates if candidates else [(" ".join(syllables), 0.0)]
        except Exception as e:
            logger.debug(f"候选生成失败: {e}")
            return [(" ".join(syllables), 0.0)]
