"""
盲文图像预处理模块 - 古籍场景优化

针对古籍盲文的特殊挑战：
- 纸张发黄、光照不均
- 霉斑、磨损、褶皱
- 盲文压印浅、对比度低

处理流程：
1. 灰度化
2. 透视矫正（可选）
3. CLAHE 自适应对比度增强
4. 非局部均值去噪
5. Top-hat 形态学增强
6. 归一化
"""

import cv2
import numpy as np
from typing import Optional, Tuple


class BraillePreprocessor:
    """盲文图像预处理器 - 古籍场景优化"""

    def __init__(self,
                 clahe_clip_limit: float = 3.0,
                 clahe_tile_size: int = 8,
                 denoise_strength: int = 15,
                 tophat_kernel_size: int = 15):
        """
        初始化预处理器

        Args:
            clahe_clip_limit: CLAHE 对比度限制（越大增强越强，但噪声也更多）
                            推荐范围：3.0-4.0（古籍场景）
            clahe_tile_size: CLAHE 分块大小（单位：像素），推荐 8x8
            denoise_strength: 非局部均值去噪强度（h 参数）
                            推荐范围：10-20，太大会模糊盲文点
            tophat_kernel_size: Top-hat 形态学核大小
                              应略大于盲文点的像素直径（通常 10-20 像素）
        """
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_size = clahe_tile_size
        self.denoise_strength = denoise_strength
        self.tophat_kernel_size = tophat_kernel_size

        # 创建 CLAHE 对象（复用以提高性能）
        self.clahe = cv2.createCLAHE(
            clipLimit=clahe_clip_limit,
            tileGridSize=(clahe_tile_size, clahe_tile_size)
        )

    def process(self, image: np.ndarray,
                perspective_correct: bool = True,
                enhance: bool = True) -> np.ndarray:
        """
        完整预处理流水线

        Args:
            image: BGR 格式的输入图像
            perspective_correct: 是否做透视矫正（用于倾斜拍摄的页面）
            enhance: 是否做增强处理（CLAHE + 去噪 + Top-hat）

        Returns:
            处理后的图像（BGR 格式）
        """
        # 1. 灰度化
        gray = self.to_grayscale(image)

        # 2. 透视矫正（如果需要）
        if perspective_correct:
            gray = self.correct_perspective(gray)

        # 3. 增强处理（如果需要）
        if enhance:
            # CLAHE 对比度增强
            gray = self.enhance_contrast(gray)

            # 非局部均值去噪
            gray = self.denoise(gray)

            # Top-hat 形态学增强
            gray = self.tophat_enhance(gray)

            # 归一化
            gray = self.normalize(gray)

        return gray

    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        灰度化

        Args:
            image: BGR 或灰度图像

        Returns:
            灰度图像
        """
        # 如果已经是灰度图，直接返回
        if len(image.shape) == 2:
            return image

        # 彩色图转灰度
        if image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(f"不支持的图像通道数: {image.shape[2]}")

    def correct_perspective(self, image: np.ndarray) -> np.ndarray:
        """
        透视矫正：检测页面四角 → 透视变换

        步骤：
        1. 边缘检测 (Canny)
        2. 查找最大轮廓
        3. 近似为四边形
        4. 透视变换到矩形

        如果检测不到四角，返回原图。

        Args:
            image: 灰度图像

        Returns:
            矫正后的图像（如果检测失败则返回原图）
        """
        try:
            # 高斯模糊以减少噪声
            blurred = cv2.GaussianBlur(image, (5, 5), 0)

            # Canny 边缘检测
            edges = cv2.Canny(blurred, 50, 150)

            # 查找轮廓
            contours, _ = cv2.findContours(
                edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            if not contours:
                return image

            # 找到最大轮廓（假设是页面边框）
            largest_contour = max(contours, key=cv2.contourArea)

            # 计算轮廓周长
            peri = cv2.arcLength(largest_contour, True)

            # 近似为多边形（epsilon = 2% 的周长）
            approx = cv2.approxPolyDP(largest_contour, 0.02 * peri, True)

            # 如果不是四边形，返回原图
            if len(approx) != 4:
                return image

            # 获取四个角点
            pts = approx.reshape(4, 2).astype(np.float32)

            # 对角点排序：左上、右上、右下、左下
            rect = self._order_points(pts)

            # 计算目标矩形的宽高
            (tl, tr, br, bl) = rect

            width_a = np.linalg.norm(br - bl)
            width_b = np.linalg.norm(tr - tl)
            max_width = int(max(width_a, width_b))

            height_a = np.linalg.norm(tr - br)
            height_b = np.linalg.norm(tl - bl)
            max_height = int(max(height_a, height_b))

            # 目标矩形的四个角点
            dst = np.array([
                [0, 0],
                [max_width - 1, 0],
                [max_width - 1, max_height - 1],
                [0, max_height - 1]
            ], dtype=np.float32)

            # 计算透视变换矩阵
            M = cv2.getPerspectiveTransform(rect, dst)

            # 执行透视变换
            warped = cv2.warpPerspective(image, M, (max_width, max_height))

            return warped

        except Exception:
            # 任何异常都返回原图
            return image

    def _order_points(self, pts: np.ndarray) -> np.ndarray:
        """
        对四个角点排序：左上、右上、右下、左下

        Args:
            pts: 4x2 的角点数组

        Returns:
            排序后的角点数组
        """
        rect = np.zeros((4, 2), dtype=np.float32)

        # 和最小的是左上角，和最大的是右下角
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]

        # 差最小的是右上角，差最大的是左下角
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]

        return rect

    def enhance_contrast(self, gray: np.ndarray) -> np.ndarray:
        """
        CLAHE 自适应直方图均衡

        目的：增强盲文压印产生的微弱阴影，使其更明显。
        对古籍纸张的非均匀光照也有很好的补偿效果。

        原理：
        - 传统直方图均衡对整个图像统一处理，容易过度增强
        - CLAHE 分块处理，每个小块独立均衡化，然后双线性插值平滑
        - clipLimit 参数限制对比度增强的幅度，防止噪声放大

        Args:
            gray: 灰度图像

        Returns:
            增强后的图像
        """
        return self.clahe.apply(gray)

    def denoise(self, image: np.ndarray) -> np.ndarray:
        """
        非局部均值去噪

        目的：抑制霉斑、纸纹等背景噪声，同时保留盲文点的边缘。

        原理：
        - 传统去噪（如高斯模糊）会模糊边缘
        - 非局部均值去噪寻找图像中相似的区域进行加权平均
        - 对纹理保持更好，不会过度模糊重要结构

        Args:
            image: 灰度图像

        Returns:
            去噪后的图像
        """
        return cv2.fastNlMeansDenoising(
            image,
            h=self.denoise_strength,  # 滤波强度
            templateWindowSize=7,      # 模板窗口大小
            searchWindowSize=21        # 搜索窗口大小
        )

    def tophat_enhance(self, gray: np.ndarray) -> np.ndarray:
        """
        White top-hat 形态学增强

        目的：增强局部凸起（盲文点），抑制大面积平滑区域（纸张背景）。

        原理：
        - top-hat = 原图 - 开操作结果
        - 开操作（先腐蚀后膨胀）会消除小的亮区域
        - 相减后只保留比周围区域"亮"的小结构

        对于盲文点：
        - 在侧光下会有亮的高光边缘
        - 这个操作能有效突出这些局部高光

        Args:
            gray: 灰度图像

        Returns:
            增强后的图像
        """
        # 创建椭圆形核（更接近盲文点的形状）
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.tophat_kernel_size, self.tophat_kernel_size)
        )

        # White top-hat 变换
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)

        # 将 top-hat 结果加回原图，增强盲文点
        enhanced = cv2.add(gray, tophat)

        return enhanced

    def normalize(self, image: np.ndarray) -> np.ndarray:
        """
        归一化到 0-255 范围

        目的：确保图像充分利用动态范围，便于后续处理

        Args:
            image: 输入图像

        Returns:
            归一化后的图像（uint8）
        """
        # 转换为 float 避免溢出
        normalized = image.astype(np.float32)

        # 归一化到 0-255
        min_val = normalized.min()
        max_val = normalized.max()

        if max_val - min_val > 0:
            normalized = (normalized - min_val) / (max_val - min_val) * 255

        return normalized.astype(np.uint8)

    def process_for_detection(self, image: np.ndarray) -> np.ndarray:
        """
        针对检测模型的预处理（可能与人眼观看不同）

        AngelinaReader 的 RetinaNet 期望的输入格式：
        - 标准的预处理流程（透视矫正 + 增强）
        - 可能需要特定的尺寸归一化

        这个方法是为未来与 AngelinaReader 集成预留的接口。
        目前与 process() 行为一致。

        Args:
            image: BGR 格式的输入图像

        Returns:
            处理后的图像（适配模型输入）
        """
        # 完整的预处理流程
        processed = self.process(
            image,
            perspective_correct=True,
            enhance=True
        )

        # TODO: 根据 AngelinaReader 模型的具体要求调整
        # 可能需要：
        # - 转换为 RGB
        # - 归一化到 [0, 1]
        # - 减去均值、除以标准差
        # - Resize 到固定大小

        return processed
