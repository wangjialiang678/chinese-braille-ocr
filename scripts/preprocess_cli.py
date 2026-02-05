#!/usr/bin/env python
"""
盲文图像预处理命令行工具

用法:
    python preprocess_cli.py input.jpg -o output.png
    python preprocess_cli.py input_dir/ -o output_dir/ --batch
"""

import sys
import argparse
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from braille_ocr import (
    BraillePreprocessor,
    load_image,
    save_image,
    resize_keep_aspect,
    print_image_info
)


def process_single_image(input_path: Path, output_path: Path, args) -> bool:
    """
    处理单张图片

    Args:
        input_path: 输入图片路径
        output_path: 输出图片路径
        args: 命令行参数

    Returns:
        是否成功
    """
    try:
        print(f"处理: {input_path}")

        # 加载图片
        image = load_image(str(input_path))

        if args.verbose:
            print_image_info(image, "输入图像")

        # 缩放（如果需要）
        if args.max_size:
            original_shape = image.shape
            image = resize_keep_aspect(image, max_size=args.max_size)
            if image.shape != original_shape:
                print(f"  缩放: {original_shape} -> {image.shape}")

        # 创建预处理器
        preprocessor = BraillePreprocessor(
            clahe_clip_limit=args.clahe,
            clahe_tile_size=args.tile_size,
            denoise_strength=args.denoise,
            tophat_kernel_size=args.tophat
        )

        # 预处理
        processed = preprocessor.process(
            image,
            perspective_correct=args.perspective,
            enhance=not args.no_enhance
        )

        if args.verbose:
            print_image_info(processed, "输出图像")

        # 保存
        save_image(processed, str(output_path))
        print(f"  保存到: {output_path}\n")

        return True

    except Exception as e:
        print(f"  错误: {e}\n")
        return False


def process_batch(input_dir: Path, output_dir: Path, args) -> None:
    """
    批量处理

    Args:
        input_dir: 输入目录
        output_dir: 输出目录
        args: 命令行参数
    """
    # 查找所有图片
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = []

    for ext in image_extensions:
        image_files.extend(input_dir.glob(f"*{ext}"))
        image_files.extend(input_dir.glob(f"*{ext.upper()}"))

    if not image_files:
        print(f"错误: 在 {input_dir} 中没有找到图片")
        return

    print(f"找到 {len(image_files)} 张图片\n")
    print("=" * 60)

    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)

    # 批量处理
    success_count = 0
    for img_path in image_files:
        output_path = output_dir / f"processed_{img_path.name}"
        if process_single_image(img_path, output_path, args):
            success_count += 1

    # 打印统计
    print("=" * 60)
    print(f"完成: {success_count}/{len(image_files)} 成功")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="盲文图像预处理工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 处理单张图片
  python preprocess_cli.py input.jpg -o output.png

  # 批量处理
  python preprocess_cli.py input_dir/ -o output_dir/ --batch

  # 自定义参数
  python preprocess_cli.py input.jpg -o output.png --clahe 4.0 --denoise 20

  # 禁用增强（只灰度化）
  python preprocess_cli.py input.jpg -o output.png --no-enhance

  # 详细输出
  python preprocess_cli.py input.jpg -o output.png -v
        """
    )

    # 必需参数
    parser.add_argument('input', type=str,
                        help='输入图片路径或目录（批量模式）')
    parser.add_argument('-o', '--output', type=str, required=True,
                        help='输出图片路径或目录（批量模式）')

    # 处理模式
    parser.add_argument('--batch', action='store_true',
                        help='批量处理模式（输入输出都是目录）')

    # 预处理参数
    parser.add_argument('--clahe', type=float, default=3.0,
                        help='CLAHE 对比度限制 (默认: 3.0)')
    parser.add_argument('--tile-size', type=int, default=8,
                        help='CLAHE 分块大小 (默认: 8)')
    parser.add_argument('--denoise', type=int, default=15,
                        help='去噪强度 (默认: 15)')
    parser.add_argument('--tophat', type=int, default=15,
                        help='Top-hat 核大小 (默认: 15)')

    # 开关
    parser.add_argument('--perspective', action='store_true',
                        help='启用透视矫正')
    parser.add_argument('--no-enhance', action='store_true',
                        help='禁用增强（只做灰度化）')

    # 其他选项
    parser.add_argument('--max-size', type=int, default=None,
                        help='图片长边最大尺寸（像素），超过会缩放')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='详细输出')

    args = parser.parse_args()

    # 验证输入
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"错误: 输入路径不存在: {input_path}")
        return 1

    # 批量模式
    if args.batch:
        if not input_path.is_dir():
            print(f"错误: 批量模式下输入必须是目录: {input_path}")
            return 1

        process_batch(input_path, output_path, args)

    # 单张模式
    else:
        if not input_path.is_file():
            print(f"错误: 输入必须是文件: {input_path}")
            return 1

        # 确保输出目录存在
        output_path.parent.mkdir(parents=True, exist_ok=True)

        success = process_single_image(input_path, output_path, args)
        return 0 if success else 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
