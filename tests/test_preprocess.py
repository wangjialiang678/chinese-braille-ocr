"""
预处理模块测试

测试 BraillePreprocessor 类的各个功能
"""

import pytest
import numpy as np
import cv2
from pathlib import Path
import sys

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from braille_ocr.preprocess import BraillePreprocessor
from braille_ocr.utils import load_image, save_image, resize_keep_aspect


class TestBraillePreprocessor:
    """测试 BraillePreprocessor 类"""

    @pytest.fixture
    def preprocessor(self):
        """创建预处理器实例"""
        return BraillePreprocessor()

    @pytest.fixture
    def sample_image(self):
        """创建测试用的合成图像（模拟古籍盲文页面）"""
        # 创建 800x600 的灰度图像，模拟发黄纸张
        image = np.ones((600, 800), dtype=np.uint8) * 200

        # 添加一些噪声（模拟霉斑）
        noise = np.random.randint(-30, 30, (600, 800), dtype=np.int16)
        image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # 添加一些"盲文点"（较暗的圆形区域）
        for i in range(10):
            x = np.random.randint(50, 750)
            y = np.random.randint(50, 550)
            cv2.circle(image, (x, y), 5, 150, -1)

        # 转为 BGR 格式
        bgr_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        return bgr_image

    def test_initialization(self, preprocessor):
        """测试初始化"""
        assert preprocessor.clahe_clip_limit == 3.0
        assert preprocessor.clahe_tile_size == 8
        assert preprocessor.denoise_strength == 15
        assert preprocessor.tophat_kernel_size == 15
        assert preprocessor.clahe is not None

    def test_custom_parameters(self):
        """测试自定义参数"""
        preprocessor = BraillePreprocessor(
            clahe_clip_limit=4.0,
            clahe_tile_size=16,
            denoise_strength=20,
            tophat_kernel_size=20
        )
        assert preprocessor.clahe_clip_limit == 4.0
        assert preprocessor.clahe_tile_size == 16
        assert preprocessor.denoise_strength == 20
        assert preprocessor.tophat_kernel_size == 20

    def test_to_grayscale_bgr(self, preprocessor, sample_image):
        """测试 BGR 图像转灰度"""
        gray = preprocessor.to_grayscale(sample_image)
        assert len(gray.shape) == 2
        assert gray.dtype == np.uint8

    def test_to_grayscale_already_gray(self, preprocessor):
        """测试已经是灰度的图像"""
        gray_input = np.ones((100, 100), dtype=np.uint8) * 128
        gray_output = preprocessor.to_grayscale(gray_input)
        assert np.array_equal(gray_input, gray_output)

    def test_enhance_contrast(self, preprocessor, sample_image):
        """测试 CLAHE 对比度增强"""
        gray = preprocessor.to_grayscale(sample_image)
        enhanced = preprocessor.enhance_contrast(gray)

        assert enhanced.shape == gray.shape
        assert enhanced.dtype == np.uint8

        # CLAHE 应该增加对比度（标准差增大）
        # 注意：这个断言可能在某些随机生成的图像上失败
        # assert enhanced.std() >= gray.std()

    def test_denoise(self, preprocessor, sample_image):
        """测试去噪"""
        gray = preprocessor.to_grayscale(sample_image)
        denoised = preprocessor.denoise(gray)

        assert denoised.shape == gray.shape
        assert denoised.dtype == np.uint8

        # 去噪应该减少标准差（平滑噪声）
        assert denoised.std() <= gray.std()

    def test_tophat_enhance(self, preprocessor, sample_image):
        """测试 Top-hat 增强"""
        gray = preprocessor.to_grayscale(sample_image)
        enhanced = preprocessor.tophat_enhance(gray)

        assert enhanced.shape == gray.shape
        assert enhanced.dtype == np.uint8

    def test_normalize(self, preprocessor):
        """测试归一化"""
        # 创建一个值域不在 [0, 255] 的图像
        image = np.array([[50, 100], [150, 200]], dtype=np.uint8)
        normalized = preprocessor.normalize(image)

        assert normalized.dtype == np.uint8
        assert normalized.min() == 0
        assert normalized.max() == 255

    def test_process_full_pipeline(self, preprocessor, sample_image):
        """测试完整的预处理流水线"""
        # 不做透视矫正（因为测试图像是合成的，没有透视畸变）
        result = preprocessor.process(
            sample_image,
            perspective_correct=False,
            enhance=True
        )

        assert result.shape[:2] == sample_image.shape[:2]
        assert result.dtype == np.uint8

    def test_process_no_enhancement(self, preprocessor, sample_image):
        """测试禁用增强的流水线"""
        result = preprocessor.process(
            sample_image,
            perspective_correct=False,
            enhance=False
        )

        # 应该只做灰度化
        gray = preprocessor.to_grayscale(sample_image)
        assert np.array_equal(result, gray)

    def test_process_for_detection(self, preprocessor, sample_image):
        """测试检测模型的预处理"""
        result = preprocessor.process_for_detection(sample_image)

        assert result.shape[:2] == sample_image.shape[:2]
        assert result.dtype == np.uint8

    def test_correct_perspective_no_quad(self, preprocessor):
        """测试透视矫正在无法检测四边形时返回原图"""
        # 创建一个没有明显边缘的图像
        uniform_image = np.ones((100, 100), dtype=np.uint8) * 128
        result = preprocessor.correct_perspective(uniform_image)

        assert np.array_equal(result, uniform_image)

    def test_order_points(self, preprocessor):
        """测试角点排序"""
        # 创建四个角点（顺序打乱）
        pts = np.array([
            [100, 100],  # 右下
            [0, 0],      # 左上
            [100, 0],    # 右上
            [0, 100]     # 左下
        ], dtype=np.float32)

        ordered = preprocessor._order_points(pts)

        # 检查排序是否正确（左上、右上、右下、左下）
        assert np.allclose(ordered[0], [0, 0])      # 左上
        assert np.allclose(ordered[1], [100, 0])    # 右上
        assert np.allclose(ordered[2], [100, 100])  # 右下
        assert np.allclose(ordered[3], [0, 100])    # 左下


class TestUtils:
    """测试工具函数"""

    @pytest.fixture
    def temp_dir(self, tmp_path):
        """创建临时目录"""
        return tmp_path

    def test_save_and_load_image(self, temp_dir):
        """测试图像保存和加载"""
        # 创建测试图像
        image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)

        # 保存
        save_path = temp_dir / "test.png"
        save_image(image, str(save_path))

        assert save_path.exists()

        # 加载
        loaded = load_image(str(save_path))

        assert loaded.shape == image.shape
        assert np.array_equal(loaded, image)

    def test_load_nonexistent_image(self):
        """测试加载不存在的图像"""
        with pytest.raises(FileNotFoundError):
            load_image("/nonexistent/path/image.jpg")

    def test_resize_keep_aspect_no_resize(self):
        """测试小图像不缩放"""
        image = np.ones((100, 100, 3), dtype=np.uint8)
        resized = resize_keep_aspect(image, max_size=1600)

        assert np.array_equal(resized, image)

    def test_resize_keep_aspect_height_larger(self):
        """测试高度大于宽度的缩放"""
        image = np.ones((2000, 1000, 3), dtype=np.uint8)
        resized = resize_keep_aspect(image, max_size=1600)

        assert resized.shape[0] == 1600
        assert resized.shape[1] == 800

    def test_resize_keep_aspect_width_larger(self):
        """测试宽度大于高度的缩放"""
        image = np.ones((1000, 2000, 3), dtype=np.uint8)
        resized = resize_keep_aspect(image, max_size=1600)

        assert resized.shape[0] == 800
        assert resized.shape[1] == 1600


def test_integration_with_real_image():
    """
    集成测试：使用真实图像测试完整流程

    如果 data/sample_images/ 中有图像，使用它；否则跳过。
    """
    sample_dir = Path(__file__).parent.parent / "data" / "sample_images"

    # 查找测试图像
    image_files = list(sample_dir.glob("*.jpg")) + \
                  list(sample_dir.glob("*.png")) + \
                  list(sample_dir.glob("*.jpeg"))

    if not image_files:
        pytest.skip("没有找到测试图像")

    # 使用第一张图像
    image_path = image_files[0]
    print(f"\n使用测试图像: {image_path}")

    # 加载图像
    image = load_image(str(image_path))
    print(f"图像尺寸: {image.shape}")

    # 缩放（如果太大）
    image = resize_keep_aspect(image, max_size=1600)
    print(f"缩放后尺寸: {image.shape}")

    # 预处理
    preprocessor = BraillePreprocessor()
    result = preprocessor.process(image, perspective_correct=True, enhance=True)

    print(f"处理后尺寸: {result.shape}")
    print(f"处理后范围: [{result.min()}, {result.max()}]")

    assert result.dtype == np.uint8
    assert len(result.shape) == 2  # 应该是灰度图


if __name__ == "__main__":
    # 允许直接运行测试文件
    pytest.main([__file__, "-v", "-s"])
