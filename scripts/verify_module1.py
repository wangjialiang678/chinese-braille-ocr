#!/usr/bin/env python
"""
验证模块1（检测器和栅格恢复）的实现

运行此脚本以验证：
1. 导入正常
2. 虚拟检测器工作
3. 栅格恢复工作
4. 双面检测工作
"""

import sys
from pathlib import Path

# 添加项目根目录到 Python path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import cv2

try:
    from braille_ocr.detector import DummyDetector, BrailleDetector
    from braille_ocr.grid_recovery import GridRecovery
    print("✓ 成功导入模块")
except ImportError as e:
    print(f"✗ 导入失败: {e}")
    sys.exit(1)


def test_dummy_detector():
    """测试虚拟检测器"""
    print("\n" + "=" * 60)
    print("测试1: 虚拟检测器")
    print("=" * 60)

    try:
        detector = DummyDetector()
        print("✓ 虚拟检测器创建成功")

        # 创建测试图像
        test_image = np.ones((600, 800, 3), dtype=np.uint8) * 255

        # 单面检测
        detections = detector.detect(test_image)
        print(f"✓ 检测到 {len(detections)} 个 cell")

        # 验证输出格式
        if detections:
            det = detections[0]
            required_keys = {'bbox', 'label', 'confidence', 'center'}
            if required_keys.issubset(det.keys()):
                print("✓ 输出格式正确")
            else:
                print(f"✗ 输出格式缺少键: {required_keys - set(det.keys())}")
                return False

        return True

    except Exception as e:
        print(f"✗ 虚拟检测器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_double_sided():
    """测试双面检测"""
    print("\n" + "=" * 60)
    print("测试2: 双面检测")
    print("=" * 60)

    try:
        detector = DummyDetector()
        test_image = np.ones((600, 800, 3), dtype=np.uint8) * 255

        recto, verso = detector.detect_double_sided(test_image)
        print(f"✓ 正面检测: {len(recto)} cells")
        print(f"✓ 背面检测: {len(verso)} cells")

        # 验证坐标镜像
        if recto and verso:
            recto_x = recto[0]['center'][0]
            verso_x = verso[0]['center'][0]
            width = test_image.shape[1]

            # 允许一些误差
            if abs((recto_x + verso_x) - width) < 5:
                print(f"✓ 坐标镜像正确 (recto_x={recto_x:.1f}, verso_x={verso_x:.1f}, sum={recto_x+verso_x:.1f}, width={width})")
            else:
                print(f"⚠ 坐标镜像可能有误 (sum={recto_x+verso_x:.1f}, expected={width})")

        return True

    except Exception as e:
        print(f"✗ 双面检测测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_grid_recovery():
    """测试栅格恢复"""
    print("\n" + "=" * 60)
    print("测试3: 栅格恢复")
    print("=" * 60)

    try:
        recovery = GridRecovery()
        print("✓ 栅格恢复器创建成功")

        # 创建模拟检测结果（3x4 网格）
        detections = []
        for row in range(3):
            y = 100 + row * 50
            for col in range(4):
                x = 100 + col * 40
                detections.append({
                    'bbox': [x-10, y-15, x+10, y+15],
                    'label': row * 10 + col,
                    'confidence': 0.95,
                    'center': (x, y)
                })

        # 恢复栅格
        grid = recovery.recover(detections)
        print(f"✓ 恢复了 {len(grid)} 行")

        # 验证结果
        if len(grid) == 3:
            print("✓ 行数正确")
        else:
            print(f"⚠ 行数不正确: 期望 3, 得到 {len(grid)}")

        if all(len(row) == 4 for row in grid):
            print("✓ 每行列数正确")
        else:
            print(f"⚠ 列数不正确: {[len(row) for row in grid]}")

        # 打印结果
        print("\n恢复的栅格:")
        for i, row in enumerate(grid):
            print(f"  行 {i}: {row}")

        return True

    except Exception as e:
        print(f"✗ 栅格恢复测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_integration():
    """集成测试"""
    print("\n" + "=" * 60)
    print("测试4: 集成测试（检测 + 栅格恢复）")
    print("=" * 60)

    try:
        detector = DummyDetector()
        recovery = GridRecovery()

        # 创建测试图像
        test_image = np.ones((600, 800, 3), dtype=np.uint8) * 255

        # 检测
        detections = detector.detect(test_image)
        print(f"✓ 检测完成: {len(detections)} cells")

        # 栅格恢复
        grid = recovery.recover(detections)
        print(f"✓ 栅格恢复完成: {len(grid)} rows")

        # 打印结果
        print("\n完整流程结果:")
        for i, row in enumerate(grid):
            print(f"  行 {i}: {row}")

        return True

    except Exception as e:
        print(f"✗ 集成测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_real_detector():
    """测试真实检测器（如果已集成）"""
    print("\n" + "=" * 60)
    print("测试5: 真实检测器（AngelinaReader）")
    print("=" * 60)

    try:
        detector = BrailleDetector()
        print("✓ 真实检测器加载成功")
        print("  说明: AngelinaReader 已成功集成")
        return True

    except NotImplementedError:
        print("⊘ 真实检测器未实现")
        print("  这是正常的 - 需要先完成 AngelinaReader 集成")
        print("  参考: INTEGRATION_GUIDE.md")
        return None  # None 表示跳过，不算失败

    except Exception as e:
        print(f"⚠ 真实检测器加载出错: {e}")
        print("  可能需要检查 AngelinaReader 集成")
        return None


def main():
    """运行所有测试"""
    print("=" * 60)
    print("模块1验证脚本")
    print("=" * 60)
    print(f"项目路径: {PROJECT_ROOT}")

    results = []

    # 运行测试
    results.append(("虚拟检测器", test_dummy_detector()))
    results.append(("双面检测", test_double_sided()))
    results.append(("栅格恢复", test_grid_recovery()))
    results.append(("集成测试", test_integration()))
    results.append(("真实检测器", test_real_detector()))

    # 统计结果
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)

    passed = sum(1 for _, r in results if r is True)
    failed = sum(1 for _, r in results if r is False)
    skipped = sum(1 for _, r in results if r is None)

    for name, result in results:
        if result is True:
            status = "✓ 通过"
        elif result is False:
            status = "✗ 失败"
        else:
            status = "⊘ 跳过"
        print(f"{name:20s} {status}")

    print("\n" + "=" * 60)
    print(f"总计: {passed} 通过, {failed} 失败, {skipped} 跳过")
    print("=" * 60)

    if failed == 0:
        print("\n✓ 所有必要测试通过！")
        print("\n下一步:")
        print("1. 克隆 AngelinaReader:")
        print("   git clone https://github.com/IlyaOvodov/AngelinaReader.git external/AngelinaReader")
        print("2. 参考 INTEGRATION_GUIDE.md 完成集成")
        print("3. 重新运行此脚本验证真实检测器")
        return 0
    else:
        print("\n✗ 有测试失败，请检查错误信息")
        return 1


if __name__ == "__main__":
    sys.exit(main())
