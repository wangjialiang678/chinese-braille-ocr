"""
工具函数模块

提供图像加载、保存、可视化等辅助功能
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import matplotlib.pyplot as plt


def load_image(path: str) -> np.ndarray:
    """
    加载图片，支持中文路径

    OpenCV 的 imread 不支持中文路径，使用 numpy 的方式绕过。

    Args:
        path: 图片路径（支持中文）

    Returns:
        BGR 格式的图像数组

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 无法解码图像
    """
    path_obj = Path(path)

    if not path_obj.exists():
        raise FileNotFoundError(f"图像文件不存在: {path}")

    # 使用 numpy 读取文件字节
    with open(path, 'rb') as f:
        image_bytes = np.frombuffer(f.read(), dtype=np.uint8)

    # 解码图像
    image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"无法解码图像: {path}")

    return image


def save_image(image: np.ndarray, path: str) -> None:
    """
    保存图片，支持中文路径

    Args:
        image: BGR 或灰度图像数组
        path: 保存路径（支持中文）

    Raises:
        ValueError: 编码失败
    """
    path_obj = Path(path)

    # 确保父目录存在
    path_obj.parent.mkdir(parents=True, exist_ok=True)

    # 编码图像
    success, encoded = cv2.imencode(path_obj.suffix, image)

    if not success:
        raise ValueError(f"无法编码图像: {path}")

    # 写入文件
    with open(path, 'wb') as f:
        f.write(encoded.tobytes())


def resize_keep_aspect(image: np.ndarray, max_size: int = 1600) -> np.ndarray:
    """
    保持宽高比缩放，长边不超过 max_size

    目的：
    - 减少内存占用和计算量
    - 避免超高分辨率图像导致的性能问题

    Args:
        image: 输入图像
        max_size: 长边的最大尺寸（像素）

    Returns:
        缩放后的图像
    """
    h, w = image.shape[:2]

    # 如果已经小于 max_size，直接返回
    if max(h, w) <= max_size:
        return image

    # 计算缩放比例
    if h > w:
        new_h = max_size
        new_w = int(w * max_size / h)
    else:
        new_w = max_size
        new_h = int(h * max_size / w)

    # 使用 INTER_AREA 插值（缩小时效果最好）
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return resized


def visualize_detections(image: np.ndarray,
                         detections: List[Dict],
                         output_path: Optional[str] = None) -> np.ndarray:
    """
    可视化检测结果：在图像上画出检测到的盲文 cell 框

    Args:
        image: 原图（BGR 或灰度）
        detections: 检测结果列表，每个元素是字典，包含：
                   - 'bbox': [x1, y1, x2, y2] 边界框
                   - 'label': str 标签（如 'braille_cell'）
                   - 'confidence': float 置信度
        output_path: 如果指定，保存到文件

    Returns:
        带标注的图像（BGR 格式）
    """
    # 如果是灰度图，转为 BGR 以便画彩色框
    if len(image.shape) == 2:
        vis_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        vis_image = image.copy()

    # 颜色和字体设置
    box_color = (0, 255, 0)  # 绿色
    text_color = (0, 255, 0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 2

    # 画框和标签
    for det in detections:
        bbox = det['bbox']
        label = det.get('label', '')
        confidence = det.get('confidence', 0.0)

        # 解析边界框
        x1, y1, x2, y2 = map(int, bbox)

        # 画矩形框
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), box_color, thickness)

        # 准备文本
        text = f"{label}: {confidence:.2f}"

        # 计算文本大小
        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, 1)

        # 画文本背景（半透明黑色）
        cv2.rectangle(
            vis_image,
            (x1, y1 - text_h - 5),
            (x1 + text_w, y1),
            (0, 0, 0),
            -1
        )

        # 画文本
        cv2.putText(
            vis_image,
            text,
            (x1, y1 - 5),
            font,
            font_scale,
            text_color,
            1,
            cv2.LINE_AA
        )

    # 如果指定了输出路径，保存
    if output_path:
        save_image(vis_image, output_path)

    return vis_image


def visualize_pipeline_steps(steps: Dict[str, np.ndarray],
                              output_path: Optional[str] = None,
                              figsize: Tuple[int, int] = (15, 10)) -> None:
    """
    可视化预处理流水线每一步的结果（用于 Notebook 展示）

    Args:
        steps: 字典，键是步骤名称，值是对应的图像
               例如: {'原图': img1, 'CLAHE增强': img2, '去噪': img3, ...}
        output_path: 如果指定，保存到文件
        figsize: 图表大小
    """
    n_steps = len(steps)

    if n_steps == 0:
        print("没有步骤可显示")
        return

    # 计算子图布局（尽量接近正方形）
    n_cols = int(np.ceil(np.sqrt(n_steps)))
    n_rows = int(np.ceil(n_steps / n_cols))

    # 创建图表
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)

    # 如果只有一个子图，axes 不是数组
    if n_steps == 1:
        axes = np.array([axes])

    # 展平 axes 数组以便迭代
    axes_flat = axes.flatten() if n_steps > 1 else axes

    # 显示每个步骤
    for idx, (step_name, img) in enumerate(steps.items()):
        ax = axes_flat[idx]

        # 根据图像类型选择 colormap
        if len(img.shape) == 2:
            # 灰度图
            ax.imshow(img, cmap='gray')
        else:
            # 彩色图（BGR -> RGB）
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)

        ax.set_title(step_name, fontsize=12)
        ax.axis('off')

    # 隐藏多余的子图
    for idx in range(n_steps, len(axes_flat)):
        axes_flat[idx].axis('off')

    plt.tight_layout()

    # 如果指定了输出路径，保存
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"图表已保存到: {output_path}")

    plt.show()


def create_grid_overlay(image: np.ndarray,
                        grid_size: int = 100,
                        color: Tuple[int, int, int] = (0, 255, 0),
                        thickness: int = 1) -> np.ndarray:
    """
    在图像上叠加网格（用于调试和可视化）

    Args:
        image: 输入图像
        grid_size: 网格大小（像素）
        color: 网格颜色（BGR）
        thickness: 线条粗细

    Returns:
        带网格的图像
    """
    # 如果是灰度图，转为 BGR
    if len(image.shape) == 2:
        output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        output = image.copy()

    h, w = output.shape[:2]

    # 画垂直线
    for x in range(0, w, grid_size):
        cv2.line(output, (x, 0), (x, h), color, thickness)

    # 画水平线
    for y in range(0, h, grid_size):
        cv2.line(output, (0, y), (w, y), color, thickness)

    return output


def get_image_stats(image: np.ndarray) -> Dict[str, any]:
    """
    获取图像统计信息（用于调试）

    Args:
        image: 输入图像

    Returns:
        包含统计信息的字典
    """
    stats = {
        'shape': image.shape,
        'dtype': image.dtype,
        'min': float(image.min()),
        'max': float(image.max()),
        'mean': float(image.mean()),
        'std': float(image.std()),
    }

    # 如果是灰度图，添加直方图信息
    if len(image.shape) == 2:
        hist = cv2.calcHist([image], [0], None, [256], [0, 256])
        stats['histogram'] = hist.flatten()

    return stats


def print_image_info(image: np.ndarray, name: str = "图像") -> None:
    """
    打印图像信息（用于调试）

    Args:
        image: 输入图像
        name: 图像名称
    """
    print(f"\n{name} 信息:")
    print(f"  形状: {image.shape}")
    print(f"  类型: {image.dtype}")
    print(f"  范围: [{image.min()}, {image.max()}]")
    print(f"  均值: {image.mean():.2f}")
    print(f"  标准差: {image.std():.2f}")
