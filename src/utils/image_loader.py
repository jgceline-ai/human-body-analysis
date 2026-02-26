"""
图像加载工具
"""
import os
import cv2
import numpy as np
from typing import List, Optional, Tuple
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import INPUT_DIR, OUTPUT_DIR, SUPPORTED_IMAGE_FORMATS


class ImageLoader:
    """
    图像加载器
    支持加载单张图片或批量加载目录中的图片
    """

    def __init__(self, input_dir: str = None):
        """
        初始化图像加载器

        Args:
            input_dir: 输入目录路径，默认使用配置中的目录
        """
        self.input_dir = input_dir or INPUT_DIR

    def load(self, path: str) -> Optional[np.ndarray]:
        """
        加载单张图片

        Args:
            path: 图片路径 (绝对路径或相对于 input_dir 的路径)

        Returns:
            图片数组 (BGR 格式) 或 None
        """
        # 如果是相对路径，则相对于 input_dir
        if not os.path.isabs(path):
            path = os.path.join(self.input_dir, path)

        if not os.path.exists(path):
            print(f"文件不存在: {path}")
            return None

        image = cv2.imread(path)
        if image is None:
            print(f"无法读取图片: {path}")
            return None

        return image

    def load_batch(self, directory: str = None) -> List[Tuple[str, np.ndarray]]:
        """
        批量加载目录中的图片

        Args:
            directory: 目录路径，默认使用 input_dir

        Returns:
            列表，每个元素为 (文件名, 图片数组) 元组
        """
        directory = directory or self.input_dir

        if not os.path.exists(directory):
            print(f"目录不存在: {directory}")
            return []

        images = []
        for filename in os.listdir(directory):
            # 检查文件扩展名
            ext = os.path.splitext(filename)[1].lower()
            if ext not in SUPPORTED_IMAGE_FORMATS:
                continue

            filepath = os.path.join(directory, filename)
            image = cv2.imread(filepath)

            if image is not None:
                images.append((filename, image))

        return images

    def get_image_paths(self, directory: str = None) -> List[str]:
        """
        获取目录中所有图片的路径

        Args:
            directory: 目录路径，默认使用 input_dir

        Returns:
            图片路径列表
        """
        directory = directory or self.input_dir

        if not os.path.exists(directory):
            return []

        paths = []
        for filename in os.listdir(directory):
            ext = os.path.splitext(filename)[1].lower()
            if ext in SUPPORTED_IMAGE_FORMATS:
                paths.append(os.path.join(directory, filename))

        return sorted(paths)

    @staticmethod
    def save(image: np.ndarray, path: str) -> bool:
        """
        保存图片

        Args:
            image: 图片数组
            path: 保存路径

        Returns:
            是否保存成功
        """
        # 确保目录存在
        directory = os.path.dirname(path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)

        success = cv2.imwrite(path, image)
        if not success:
            print(f"保存图片失败: {path}")
        return success

    @staticmethod
    def is_valid_image(path: str) -> bool:
        """
        检查文件是否为有效的图片

        Args:
            path: 文件路径

        Returns:
            是否为有效图片
        """
        ext = os.path.splitext(path)[1].lower()
        if ext not in SUPPORTED_IMAGE_FORMATS:
            return False

        image = cv2.imread(path)
        return image is not None
