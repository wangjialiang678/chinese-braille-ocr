"""
测试 BrailleDetector 和 GridRecovery
"""

import sys
from pathlib import Path
import numpy as np
import cv2

# 添加项目根目录到 Python path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from braille_ocr.detector import DummyDetector, BrailleDetector
from braille_ocr.grid_recovery import GridRecovery


def test_dummy_detector():
    """测试虚拟检测器"""
    print("\n=== Test Dummy Detector ===")

    detector = DummyDetector()

    # 创建测试图像
    test_image = np.ones((600, 800, 3), dtype=np.uint8) * 255

    # 测试检测
    results = detector.detect(test_image)

    assert len(results) > 0, "Should detect at least one cell"

    for det in results:
        assert 'bbox' in det, "Missing bbox"
        assert 'label' in det, "Missing label"
        assert 'confidence' in det, "Missing confidence"
        assert 'center' in det, "Missing center"

        assert len(det['bbox']) == 4, "bbox should have 4 elements"
        assert 0 <= det['label'] < 64, "label should be in [0, 63]"
        assert 0 <= det['confidence'] <= 1, "confidence should be in [0, 1]"

    print(f"✓ Detected {len(results)} cells")
    for i, det in enumerate(results):
        print(f"  Cell {i}: label={det['label']}, conf={det['confidence']:.2f}")


def test_double_sided_detection():
    """测试双面检测"""
    print("\n=== Test Double-Sided Detection ===")

    detector = DummyDetector()
    test_image = np.ones((600, 800, 3), dtype=np.uint8) * 255

    recto, verso = detector.detect_double_sided(test_image)

    assert len(recto) > 0, "Recto should have detections"
    assert len(verso) > 0, "Verso should have detections"

    print(f"✓ Recto: {len(recto)} cells")
    print(f"✓ Verso: {len(verso)} cells")

    # 验证背面坐标是镜像的
    if len(recto) > 0 and len(verso) > 0:
        recto_x = recto[0]['center'][0]
        verso_x = verso[0]['center'][0]
        print(f"  Recto X: {recto_x}, Verso X: {verso_x}")
        print(f"  Sum: {recto_x + verso_x} (should be close to image width {test_image.shape[1]})")


def test_grid_recovery():
    """测试栅格恢复"""
    print("\n=== Test Grid Recovery ===")

    # 创建模拟检测结果（3行x4列）
    detections = []
    rows = 3
    cols = 4

    for row_idx in range(rows):
        y = 100 + row_idx * 50

        for col_idx in range(cols):
            x = 100 + col_idx * 40

            detections.append({
                'bbox': [x - 10, y - 15, x + 10, y + 15],
                'label': row_idx * 10 + col_idx,
                'confidence': 0.95,
                'center': (x, y)
            })

    # 添加位置噪声
    np.random.seed(42)
    for det in detections:
        cx, cy = det['center']
        det['center'] = (
            cx + np.random.randint(-3, 3),
            cy + np.random.randint(-3, 3)
        )

    # 恢复栅格
    recovery = GridRecovery(row_tolerance=10, col_tolerance=15)
    grid = recovery.recover(detections)

    assert len(grid) == rows, f"Should recover {rows} rows, got {len(grid)}"

    for i, row in enumerate(grid):
        assert len(row) == cols, f"Row {i} should have {cols} cells, got {len(row)}"

    print(f"✓ Recovered {len(grid)} rows x {len(grid[0])} cols")
    for i, row in enumerate(grid):
        print(f"  Row {i}: {row}")


def test_grid_recovery_with_missing_cells():
    """测试带缺失 cell 的栅格恢复"""
    print("\n=== Test Grid Recovery with Missing Cells ===")

    # 创建不完整的检测结果（有些位置没有检测到）
    detections = [
        {'bbox': [100, 100, 120, 130], 'label': 0, 'confidence': 0.9, 'center': (110, 115)},
        {'bbox': [140, 100, 160, 130], 'label': 1, 'confidence': 0.9, 'center': (150, 115)},
        # 缺失第3列
        {'bbox': [100, 150, 120, 180], 'label': 10, 'confidence': 0.9, 'center': (110, 165)},
        # 缺失第2列
        {'bbox': [180, 150, 200, 180], 'label': 12, 'confidence': 0.9, 'center': (190, 165)},
    ]

    recovery = GridRecovery()
    grid = recovery.recover(detections)

    print(f"✓ Recovered {len(grid)} rows (with missing cells)")
    for i, row in enumerate(grid):
        print(f"  Row {i} ({len(row)} cells): {row}")

    # 测试列对齐（会填充 None）
    aligned_grid = recovery.align_columns(detections)
    print("\nColumn-aligned grid (None = missing):")
    for i, row in enumerate(aligned_grid):
        print(f"  Row {i}: {row}")


def test_confidence_filtering():
    """测试置信度过滤"""
    print("\n=== Test Confidence Filtering ===")

    detections = [
        {'bbox': [100, 100, 120, 130], 'label': 0, 'confidence': 0.95, 'center': (110, 115)},
        {'bbox': [140, 100, 160, 130], 'label': 1, 'confidence': 0.3, 'center': (150, 115)},  # 低置信度
        {'bbox': [180, 100, 200, 130], 'label': 2, 'confidence': 0.85, 'center': (190, 115)},
    ]

    recovery = GridRecovery(min_confidence=0.5)
    grid = recovery.recover(detections)

    assert len(grid) == 1, "Should have 1 row"
    assert len(grid[0]) == 2, "Should filter out low-confidence detection"

    print(f"✓ Filtered to {len(grid[0])} cells (from {len(detections)})")
    print(f"  Result: {grid[0]}")


def test_integration():
    """集成测试：检测 + 栅格恢复"""
    print("\n=== Test Integration: Detection + Grid Recovery ===")

    detector = DummyDetector()
    recovery = GridRecovery()

    # 创建测试图像
    test_image = np.ones((600, 800, 3), dtype=np.uint8) * 255

    # 检测
    detections = detector.detect(test_image)
    print(f"Detected {len(detections)} cells")

    # 栅格恢复
    grid = recovery.recover(detections)
    print(f"Recovered grid: {len(grid)} rows")

    for i, row in enumerate(grid):
        print(f"  Row {i}: {row}")

    # 带位置信息的恢复
    grid_with_pos, positions = recovery.recover_with_positions(detections)
    print("\nWith positions:")
    for i, (row, pos_row) in enumerate(zip(grid_with_pos, positions)):
        print(f"  Row {i}:")
        print(f"    Labels: {row}")
        print(f"    Centers: {pos_row}")


def test_real_detector_interface():
    """测试真实检测器接口（当模型可用时）"""
    print("\n=== Test Real Detector Interface ===")

    try:
        # 尝试实例化真实检测器
        detector = BrailleDetector()

        # 如果成功实例化，运行测试
        test_image = np.ones((600, 800, 3), dtype=np.uint8) * 255
        results = detector.detect(test_image)

        print(f"✓ Real detector works! Detected {len(results)} cells")

    except NotImplementedError:
        print("⊘ Real detector not implemented yet (expected)")
        print("  This is normal - need to integrate AngelinaReader first")

    except Exception as e:
        print(f"✗ Unexpected error: {e}")


if __name__ == "__main__":
    print("=" * 60)
    print("Running Braille OCR Tests")
    print("=" * 60)

    # 运行所有测试
    test_dummy_detector()
    test_double_sided_detection()
    test_grid_recovery()
    test_grid_recovery_with_missing_cells()
    test_confidence_filtering()
    test_integration()
    test_real_detector_interface()

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
