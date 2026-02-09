#!/usr/bin/env python3
"""
中文盲文 OCR 命令行工具

用法：
    python -m scripts.recognize input.jpg
    python -m scripts.recognize input.jpg --output result.txt
    python -m scripts.recognize input.jpg --save-steps --output-dir output/
"""

import argparse
import logging
import sys
from pathlib import Path

# 确保项目根目录在 path 中
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from braille_ocr.pipeline import BrailleOCRPipeline


def main():
    parser = argparse.ArgumentParser(description="中文盲文 OCR 识别工具")
    parser.add_argument("input", help="输入图片路径")
    parser.add_argument("--output", "-o", help="输出文本文件路径")
    parser.add_argument("--model", help="模型权重路径（仅 angelina 后端）")
    parser.add_argument("--backend", choices=["auto", "yolo", "angelina", "dummy"],
                        default="auto", help="检测后端 (默认: auto)")
    parser.add_argument("--translator", choices=["auto", "mt5", "rule"],
                        default="auto", help="翻译后端 (默认: auto)")
    parser.add_argument("--no-double-sided", action="store_true",
                        help="禁用双面盲文分离")
    parser.add_argument("--save-steps", action="store_true",
                        help="保存每步中间结果")
    parser.add_argument("--output-dir", default="output",
                        help="中间结果保存目录")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="详细输出")

    args = parser.parse_args()

    # 配置日志
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    # 检查输入文件
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"错误：文件不存在: {input_path}", file=sys.stderr)
        sys.exit(1)

    # 初始化流水线
    pipeline = BrailleOCRPipeline(
        model_path=args.model,
        backend=args.backend,
        translator=args.translator,
        use_double_sided=not args.no_double_sided,
    )

    # 识别
    result = pipeline.recognize(
        str(input_path),
        save_steps=args.save_steps,
    )

    # 输出结果
    print("\n" + "=" * 60)
    print("识别结果")
    print("=" * 60)
    print(f"\n汉字文本:\n{result.chinese_text}")
    print(f"\n拼音序列:\n{result.pinyin_text}")
    print(f"\n盲文 Unicode:\n{result.braille_unicode}")
    print(f"\n检测到 {result.num_cells} 个盲文 cell")
    print(f"平均置信度: {result.avg_confidence:.2f}")
    print("=" * 60)

    # 保存到文件
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(result.chinese_text, encoding="utf-8")
        print(f"\n结果已保存到: {output_path}")

    # 保存中间结果
    if args.save_steps and result.pipeline_steps:
        import cv2
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, img in result.pipeline_steps.items():
            save_path = output_dir / f"{name}.jpg"
            cv2.imwrite(str(save_path), img)
            print(f"  保存: {save_path}")


if __name__ == "__main__":
    main()
