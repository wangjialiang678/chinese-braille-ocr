"""
生成合成的盲文测试图片

用于在没有真实图片时测试预处理模块
"""

import cv2
import numpy as np
from pathlib import Path
import sys

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def generate_braille_cell(image: np.ndarray, x: int, y: int,
                          pattern: str, dot_radius: int = 5,
                          intensity_variation: int = 20) -> None:
    """
    在图像上绘制一个盲文方格

    Args:
        image: 图像数组
        x, y: 方格左上角坐标
        pattern: 6位二进制字符串，表示6个点的开关状态（如 "101010"）
        dot_radius: 点的半径
        intensity_variation: 强度变化范围（模拟不均匀压印）
    """
    # 盲文点的相对位置（3行2列）
    # 点的编号：
    # 1 4
    # 2 5
    # 3 6
    dot_positions = [
        (10, 10),   # 点1
        (10, 25),   # 点2
        (10, 40),   # 点3
        (25, 10),   # 点4
        (25, 25),   # 点5
        (25, 40),   # 点6
    ]

    for i, (dx, dy) in enumerate(dot_positions):
        if i < len(pattern) and pattern[i] == '1':
            # 计算点的中心
            center_x = x + dx
            center_y = y + dy

            # 随机变化强度（模拟压印深浅不一）
            intensity = 150 + np.random.randint(-intensity_variation, intensity_variation)
            intensity = np.clip(intensity, 100, 200)

            # 绘制点（实心圆，较暗）
            cv2.circle(image, (center_x, center_y), dot_radius, int(intensity), -1)


def add_paper_texture(image: np.ndarray, strength: int = 10) -> np.ndarray:
    """
    添加纸张纹理

    Args:
        image: 输入图像
        strength: 纹理强度

    Returns:
        添加纹理后的图像
    """
    # 生成高频噪声（模拟纸张纤维）
    noise = np.random.randint(-strength, strength, image.shape, dtype=np.int16)
    textured = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return textured


def add_stains(image: np.ndarray, n_stains: int = 5) -> np.ndarray:
    """
    添加污渍/霉斑

    Args:
        image: 输入图像
        n_stains: 污渍数量

    Returns:
        添加污渍后的图像
    """
    h, w = image.shape
    result = image.copy()

    for _ in range(n_stains):
        # 随机位置和大小
        x = np.random.randint(0, w)
        y = np.random.randint(0, h)
        radius = np.random.randint(20, 60)
        intensity = np.random.randint(120, 180)

        # 绘制半透明圆形（模拟污渍）
        overlay = result.copy()
        cv2.circle(overlay, (x, y), radius, intensity, -1)

        # 混合
        alpha = 0.3
        result = cv2.addWeighted(result, 1 - alpha, overlay, alpha, 0)

    return result.astype(np.uint8)


def add_lighting_gradient(image: np.ndarray) -> np.ndarray:
    """
    添加光照渐变（模拟非均匀照明）

    Args:
        image: 输入图像

    Returns:
        添加光照渐变后的图像
    """
    h, w = image.shape

    # 创建渐变矩阵（从左上到右下）
    x_gradient = np.linspace(1.0, 0.8, w)
    y_gradient = np.linspace(1.0, 0.85, h)
    gradient = np.outer(y_gradient, x_gradient)

    # 应用渐变
    result = (image.astype(np.float32) * gradient).astype(np.uint8)

    return result


def generate_braille_page(width: int = 800, height: int = 600,
                          n_lines: int = 10, n_cells_per_line: int = 15,
                          degradation_level: str = "medium") -> np.ndarray:
    """
    生成一个完整的合成盲文页面

    Args:
        width, height: 图像尺寸
        n_lines: 行数
        n_cells_per_line: 每行的方格数
        degradation_level: 退化程度 ("light", "medium", "heavy")

    Returns:
        合成的盲文页面图像
    """
    # 创建底色（发黄的纸张）
    paper_color = 220
    image = np.ones((height, width), dtype=np.uint8) * paper_color

    # 添加纸张纹理
    texture_strength = {"light": 5, "medium": 10, "heavy": 15}[degradation_level]
    image = add_paper_texture(image, strength=texture_strength)

    # 添加光照渐变
    if degradation_level in ["medium", "heavy"]:
        image = add_lighting_gradient(image)

    # 计算方格间距
    cell_width = 40
    cell_height = 55
    margin_x = 50
    margin_y = 30
    spacing_x = (width - 2 * margin_x - cell_width) // (n_cells_per_line - 1)
    spacing_y = (height - 2 * margin_y - cell_height) // (n_lines - 1)

    # 生成随机盲文内容
    common_patterns = [
        "100000", "110000", "100100", "100110", "100010",  # a-e
        "110100", "110110", "110010", "010100", "010110",  # f-j
        "101000", "111000", "101100", "101110", "101010",  # k-o
        "111100", "111110", "111010", "011100", "011110",  # p-t
    ]

    for line_idx in range(n_lines):
        for cell_idx in range(n_cells_per_line):
            # 计算位置
            x = margin_x + cell_idx * spacing_x
            y = margin_y + line_idx * spacing_y

            # 随机选择一个盲文字符
            pattern = np.random.choice(common_patterns)

            # 绘制盲文方格
            intensity_var = {"light": 10, "medium": 20, "heavy": 30}[degradation_level]
            generate_braille_cell(image, x, y, pattern,
                                dot_radius=4 if degradation_level == "heavy" else 5,
                                intensity_variation=intensity_var)

    # 添加污渍
    if degradation_level in ["medium", "heavy"]:
        n_stains = {"medium": 3, "heavy": 7}[degradation_level]
        image = add_stains(image, n_stains=n_stains)

    # 添加轻微模糊（模拟拍摄时的轻微失焦）
    if degradation_level == "heavy":
        image = cv2.GaussianBlur(image, (3, 3), 0.5)

    return image


def main():
    """主函数"""
    print("=" * 60)
    print("生成合成盲文测试图片")
    print("=" * 60)
    print()

    # 输出目录
    output_dir = project_root / "data" / "sample_images"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 生成三种退化程度的图片
    levels = ["light", "medium", "heavy"]

    for level in levels:
        print(f"生成 {level} 级别退化图片...")

        # 生成图片
        image = generate_braille_page(degradation_level=level)

        # 保存
        output_path = output_dir / f"synthetic_{level}.png"
        cv2.imwrite(str(output_path), image)

        print(f"  保存到: {output_path}")
        print(f"  尺寸: {image.shape}")
        print()

    print("=" * 60)
    print("生成完成!")
    print(f"保存位置: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
