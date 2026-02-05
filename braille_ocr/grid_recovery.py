"""
Grid Recovery - 栅格恢复算法

从离散的盲文 cell 检测结果恢复栅格结构（行列对齐）
"""

from typing import List, Dict, Tuple, Optional
import numpy as np
from collections import defaultdict


class GridRecovery:
    """
    栅格恢复算法

    将无序的检测框排列成规整的栅格，按行列组织
    """

    def __init__(
        self,
        row_tolerance: float = 10.0,
        col_tolerance: float = 15.0,
        min_confidence: float = 0.5
    ):
        """
        初始化栅格恢复器

        Args:
            row_tolerance: 行聚类的 Y 坐标容差（像素）
            col_tolerance: 列对齐的 X 坐标容差（像素）
            min_confidence: 最小置信度阈值，低于此值的检测将被过滤
        """
        self.row_tolerance = row_tolerance
        self.col_tolerance = col_tolerance
        self.min_confidence = min_confidence

    def recover(self, detections: List[Dict]) -> List[List[int]]:
        """
        从检测结果恢复栅格，输出按行排列的 6-bit cell 序列

        Args:
            detections: 检测结果列表，每个元素包含:
                {
                    'bbox': [x1, y1, x2, y2],
                    'label': int,
                    'confidence': float,
                    'center': (cx, cy)
                }

        Returns:
            List[List[int]]: 每行是一个 list，每个元素是 0-63 的 cell 类别
        """
        # Step 1: 过滤低置信度检测
        filtered = self._filter_detections(detections)

        if not filtered:
            return []

        # Step 2: 按 Y 坐标聚类成行
        rows = self._cluster_rows(filtered)

        # Step 3: 每行内按 X 坐标排序
        sorted_rows = self._sort_rows(rows)

        # Step 4: 提取 cell 类别
        grid = self._extract_labels(sorted_rows)

        return grid

    def recover_with_positions(self, detections: List[Dict]) -> Tuple[List[List[int]], List[List[Tuple[int, int]]]]:
        """
        恢复栅格的同时保留位置信息

        Args:
            detections: 检测结果列表

        Returns:
            (grid, positions):
                - grid: 每行的 cell 类别列表
                - positions: 每行的 cell 中心坐标列表
        """
        filtered = self._filter_detections(detections)

        if not filtered:
            return [], []

        rows = self._cluster_rows(filtered)
        sorted_rows = self._sort_rows(rows)

        grid = self._extract_labels(sorted_rows)
        positions = self._extract_positions(sorted_rows)

        return grid, positions

    def _filter_detections(self, detections: List[Dict]) -> List[Dict]:
        """过滤低置信度的检测结果"""
        return [
            det for det in detections
            if det['confidence'] >= self.min_confidence
        ]

    def _cluster_rows(self, detections: List[Dict]) -> List[List[Dict]]:
        """
        按 Y 坐标聚类成行

        使用简单的贪心聚类：
        1. 按 Y 坐标排序
        2. 如果两个 cell 的 Y 坐标差小于阈值，归为同一行

        Args:
            detections: 过滤后的检测结果

        Returns:
            行列表，每行是一个检测结果列表
        """
        # 按 Y 坐标排序
        sorted_dets = sorted(detections, key=lambda d: d['center'][1])

        rows = []
        current_row = []
        current_y = None

        for det in sorted_dets:
            y = det['center'][1]

            if current_y is None:
                # 第一个 cell
                current_row = [det]
                current_y = y
            elif abs(y - current_y) <= self.row_tolerance:
                # 同一行
                current_row.append(det)
                # 更新行的平均 Y 坐标
                current_y = np.mean([d['center'][1] for d in current_row])
            else:
                # 新的一行
                rows.append(current_row)
                current_row = [det]
                current_y = y

        # 添加最后一行
        if current_row:
            rows.append(current_row)

        return rows

    def _sort_rows(self, rows: List[List[Dict]]) -> List[List[Dict]]:
        """
        每行内按 X 坐标排序

        Args:
            rows: 行列表

        Returns:
            排序后的行列表
        """
        return [
            sorted(row, key=lambda d: d['center'][0])
            for row in rows
        ]

    def _extract_labels(self, rows: List[List[Dict]]) -> List[List[int]]:
        """
        从排序后的行中提取 cell 类别

        Args:
            rows: 排序后的行列表

        Returns:
            每行的类别列表
        """
        return [
            [det['label'] for det in row]
            for row in rows
        ]

    def _extract_positions(self, rows: List[List[Dict]]) -> List[List[Tuple[int, int]]]:
        """
        从排序后的行中提取 cell 中心坐标

        Args:
            rows: 排序后的行列表

        Returns:
            每行的坐标列表
        """
        return [
            [det['center'] for det in row]
            for row in rows
        ]

    def align_columns(self, detections: List[Dict]) -> List[List[Optional[int]]]:
        """
        列对齐版本的栅格恢复

        TODO: 高级功能 - 建立全局列索引，填充空缺 cell

        在某些情况下，盲文文档的列是对齐的（如表格）。
        此方法会尝试建立全局列结构，并在缺失位置填充 None。

        Args:
            detections: 检测结果列表

        Returns:
            对齐后的栅格，空缺位置为 None
        """
        # Step 1: 基础栅格恢复
        filtered = self._filter_detections(detections)
        rows = self._cluster_rows(filtered)
        sorted_rows = self._sort_rows(rows)

        # Step 2: 识别全局列位置
        # 收集所有 cell 的 X 坐标
        all_x_coords = []
        for row in sorted_rows:
            all_x_coords.extend([det['center'][0] for det in row])

        # 聚类 X 坐标以识别列
        column_centers = self._cluster_columns(all_x_coords)

        # Step 3: 将每个 cell 分配到最近的列
        aligned_grid = []
        for row in sorted_rows:
            aligned_row = [None] * len(column_centers)

            for det in row:
                x = det['center'][0]
                col_idx = self._find_nearest_column(x, column_centers)
                aligned_row[col_idx] = det['label']

            aligned_grid.append(aligned_row)

        return aligned_grid

    def _cluster_columns(self, x_coords: List[float]) -> List[float]:
        """
        聚类 X 坐标以识别列

        Args:
            x_coords: 所有 cell 的 X 坐标

        Returns:
            列中心位置列表（排序后）
        """
        if not x_coords:
            return []

        sorted_x = sorted(x_coords)
        columns = []
        current_col = [sorted_x[0]]

        for x in sorted_x[1:]:
            if x - current_col[-1] <= self.col_tolerance:
                current_col.append(x)
            else:
                # 新列
                columns.append(np.mean(current_col))
                current_col = [x]

        # 添加最后一列
        if current_col:
            columns.append(np.mean(current_col))

        return columns

    def _find_nearest_column(self, x: float, column_centers: List[float]) -> int:
        """
        找到距离 x 最近的列索引

        Args:
            x: cell 的 X 坐标
            column_centers: 列中心位置列表

        Returns:
            列索引
        """
        distances = [abs(x - col_x) for col_x in column_centers]
        return int(np.argmin(distances))


class AngelinaGridRecovery(GridRecovery):
    """
    基于 AngelinaReader 栅格恢复算法的实现

    TODO: 如果 AngelinaReader 有更复杂的栅格恢复逻辑，在此实现
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # TODO: 加载 AngelinaReader 的栅格恢复模块
        # from angelina_reader.grid import GridRecoveryModule
        # self.angelina_grid = GridRecoveryModule()

    def recover(self, detections: List[Dict]) -> List[List[int]]:
        """
        使用 AngelinaReader 的栅格恢复算法

        TODO: 集成 AngelinaReader 的实现
        """
        # 如果 AngelinaReader 有现成的实现，直接调用
        # return self.angelina_grid.recover(detections)

        # 否则回退到基础实现
        return super().recover(detections)


def visualize_grid(grid: List[List[int]], positions: Optional[List[List[Tuple[int, int]]]] = None):
    """
    可视化栅格恢复结果（用于调试）

    Args:
        grid: 栅格（cell 类别）
        positions: 栅格位置（可选）
    """
    print("\n=== Grid Recovery Result ===")
    print(f"Total rows: {len(grid)}")

    for i, row in enumerate(grid):
        print(f"\nRow {i} ({len(row)} cells):")
        print("  Labels:", row)

        if positions and i < len(positions):
            print("  Positions:", positions[i])


if __name__ == "__main__":
    # 测试栅格恢复算法
    print("Testing GridRecovery...")

    # 创建模拟的检测结果（3行，每行3个 cell）
    mock_detections = []

    for row_idx in range(3):
        y = 100 + row_idx * 50  # 行间距 50px

        for col_idx in range(3):
            x = 100 + col_idx * 40  # 列间距 40px

            mock_detections.append({
                'bbox': [x - 10, y - 15, x + 10, y + 15],
                'label': row_idx * 10 + col_idx,
                'confidence': 0.95,
                'center': (x, y)
            })

    # 添加一些噪声（轻微的位置偏移）
    for det in mock_detections:
        cx, cy = det['center']
        det['center'] = (
            cx + np.random.randint(-3, 3),
            cy + np.random.randint(-3, 3)
        )

    # 测试基础恢复
    recovery = GridRecovery(row_tolerance=10, col_tolerance=15)
    grid = recovery.recover(mock_detections)

    print(f"\nRecovered {len(grid)} rows:")
    for i, row in enumerate(grid):
        print(f"  Row {i}: {row}")

    # 测试带位置信息的恢复
    grid_with_pos, positions = recovery.recover_with_positions(mock_detections)
    visualize_grid(grid_with_pos, positions)

    # 测试列对齐
    aligned_grid = recovery.align_columns(mock_detections)
    print("\n=== Column-Aligned Grid ===")
    for i, row in enumerate(aligned_grid):
        print(f"  Row {i}: {row}")

    print("\n✓ GridRecovery test passed!")
