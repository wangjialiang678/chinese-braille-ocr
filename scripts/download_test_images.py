"""
下载测试用的盲文图片

从公开资源下载盲文图片用于测试预处理模块
"""

import urllib.request
import sys
from pathlib import Path


def download_file(url: str, output_path: Path) -> bool:
    """
    下载文件

    Args:
        url: 下载链接
        output_path: 保存路径

    Returns:
        是否成功
    """
    try:
        print(f"正在下载: {url}")
        print(f"保存到: {output_path}")

        # 确保目录存在
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 下载
        urllib.request.urlretrieve(url, output_path)

        # 检查文件大小
        size = output_path.stat().st_size
        print(f"下载完成，文件大小: {size / 1024:.1f} KB\n")

        return True

    except Exception as e:
        print(f"下载失败: {e}\n")
        return False


def main():
    """主函数"""
    # 项目根目录
    project_root = Path(__file__).parent.parent
    output_dir = project_root / "data" / "sample_images"

    print("=" * 60)
    print("下载测试用盲文图片")
    print("=" * 60)
    print()

    # 测试图片列表（来自 AngelinaReader 和其他公开资源）
    images = [
        {
            "url": "https://raw.githubusercontent.com/IlyaOvodov/AngelinaReader/master/tests/data/test1.jpg",
            "filename": "angelina_test1.jpg",
            "description": "AngelinaReader 测试图 1"
        },
        {
            "url": "https://raw.githubusercontent.com/IlyaOvodov/AngelinaReader/master/tests/data/test2.jpg",
            "filename": "angelina_test2.jpg",
            "description": "AngelinaReader 测试图 2"
        },
        {
            "url": "https://raw.githubusercontent.com/IlyaOvodov/AngelinaReader/master/tests/data/test3.jpg",
            "filename": "angelina_test3.jpg",
            "description": "AngelinaReader 测试图 3"
        },
    ]

    # 下载统计
    success_count = 0
    total_count = len(images)

    # 逐个下载
    for img_info in images:
        print(f"描述: {img_info['description']}")

        output_path = output_dir / img_info['filename']

        # 如果文件已存在，询问是否覆盖
        if output_path.exists():
            print(f"文件已存在，跳过: {output_path}")
            print()
            success_count += 1
            continue

        # 下载
        if download_file(img_info['url'], output_path):
            success_count += 1

    # 打印结果
    print("=" * 60)
    print(f"下载完成: {success_count}/{total_count} 成功")
    print(f"保存位置: {output_dir}")
    print("=" * 60)

    # 如果全部失败，提供备用方案
    if success_count == 0:
        print("\n所有图片下载失败，可能原因：")
        print("1. 网络连接问题")
        print("2. GitHub 访问受限")
        print()
        print("备用方案：")
        print("1. 手动从以下链接下载图片：")
        for img_info in images:
            print(f"   - {img_info['url']}")
        print()
        print(f"2. 保存到目录: {output_dir}")
        print()
        print("3. 或者使用自己拍摄的盲文书籍照片")

        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
