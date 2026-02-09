from setuptools import setup, find_packages

setup(
    name="braille-ocr",
    version="0.1.0",
    description="中文盲文 OCR 识别与转换系统",
    author="Braille OCR Team",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "opencv-python>=4.8.0",
        "numpy>=1.24.0",
        "Pillow>=10.0.0",
        "Pinyin2Hanzi>=0.1.1",
        "pypinyin>=0.49.0",
        "tqdm>=4.65.0",
        "click>=8.1.0",
    ],
    extras_require={
        "liblouis": ["louis>=3.28.0"],
        "notebook": ["jupyter", "matplotlib", "ipywidgets"],
        "yolo": ["ultralytics>=8.0.0"],
        "mt5": ["transformers>=4.30.0", "sentencepiece>=0.1.99"],
        "all": [
            "ultralytics>=8.0.0",
            "transformers>=4.30.0",
            "sentencepiece>=0.1.99",
        ],
    },
    entry_points={
        "console_scripts": [
            "braille-ocr=scripts.recognize:main",
        ],
    },
)
