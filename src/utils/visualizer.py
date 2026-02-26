"""
可视化工具 - 生成分析结果图片
"""
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import (
    KEYPOINT_COLOR,
    SKELETON_COLOR,
    KEYPOINT_RADIUS,
    SKELETON_THICKNESS
)
from src.analyzer.pose_detector import Landmark, SKELETON_CONNECTIONS


class Visualizer:
    """
    可视化工具
    在图片上绘制关键点、骨架和分析结果
    """

    def __init__(
        self,
        keypoint_color: Tuple[int, int, int] = None,
        skeleton_color: Tuple[int, int, int] = None,
        keypoint_radius: int = None,
        skeleton_thickness: int = None
    ):
        """
        初始化可视化工具

        Args:
            keypoint_color: 关键点颜色 (BGR)
            skeleton_color: 骨架颜色 (BGR)
            keypoint_radius: 关键点半径
            skeleton_thickness: 骨架线宽
        """
        self.keypoint_color = keypoint_color or KEYPOINT_COLOR
        self.skeleton_color = skeleton_color or SKELETON_COLOR
        self.keypoint_radius = keypoint_radius or KEYPOINT_RADIUS
        self.skeleton_thickness = skeleton_thickness or SKELETON_THICKNESS

        # 定义骨架颜色分组
        self.skeleton_colors = {
            # 头部 - 黄色
            "head": (0, 255, 255),
            # 躯干 - 绿色
            "torso": (0, 255, 0),
            # 左臂 - 蓝色
            "left_arm": (255, 0, 0),
            # 右臂 - 红色
            "right_arm": (0, 0, 255),
            # 左腿 - 青色
            "left_leg": (255, 255, 0),
            # 右腿 - 紫色
            "right_leg": (255, 0, 255)
        }

    def _get_landmark_pixel_coords(
        self,
        landmark: Landmark,
        image_shape: tuple
    ) -> Tuple[int, int]:
        """获取关键点的像素坐标"""
        height, width = image_shape[:2]
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        return (x, y)

    def draw_keypoints(
        self,
        image: np.ndarray,
        landmarks: Dict[str, Landmark],
        show_visibility: bool = True
    ) -> np.ndarray:
        """
        在图片上绘制关键点

        Args:
            image: 原始图片
            landmarks: 关键点字典
            show_visibility: 是否根据可见度调整透明度

        Returns:
            标注后的图片
        """
        result = image.copy()

        for name, landmark in landmarks.items():
            if landmark.visibility < 0.3:  # 跳过低可见度的点
                continue

            x, y = self._get_landmark_pixel_coords(landmark, image.shape)

            # 根据可见度调整颜色强度
            if show_visibility:
                intensity = int(255 * landmark.visibility)
                color = (
                    int(self.keypoint_color[0] * landmark.visibility),
                    int(self.keypoint_color[1] * landmark.visibility),
                    int(self.keypoint_color[2] * landmark.visibility)
                )
            else:
                color = self.keypoint_color

            # 绘制关键点
            cv2.circle(result, (x, y), self.keypoint_radius, color, -1)

            # 绘制关键点名称
            cv2.putText(
                result,
                name.replace("_", " ")[:10],
                (x + 5, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.3,
                (255, 255, 255),
                1
            )

        return result

    def draw_skeleton(
        self,
        image: np.ndarray,
        landmarks: Dict[str, Landmark]
    ) -> np.ndarray:
        """
        在图片上绘制骨架

        Args:
            image: 原始图片
            landmarks: 关键点字典

        Returns:
            标注后的图片
        """
        result = image.copy()

        # 定义连接的分组
        connection_groups = {
            # 头部连接
            ("nose", "left_eye_inner"): "head",
            ("nose", "right_eye_inner"): "head",
            ("left_eye_inner", "left_eye"): "head",
            ("right_eye_inner", "right_eye"): "head",
            ("left_eye", "left_eye_outer"): "head",
            ("right_eye", "right_eye_outer"): "head",
            ("left_eye_outer", "left_ear"): "head",
            ("right_eye_outer", "right_ear"): "head",

            # 躯干连接
            ("left_shoulder", "right_shoulder"): "torso",
            ("left_shoulder", "left_hip"): "torso",
            ("right_shoulder", "right_hip"): "torso",
            ("left_hip", "right_hip"): "torso",

            # 左臂
            ("left_shoulder", "left_elbow"): "left_arm",
            ("left_elbow", "left_wrist"): "left_arm",
            ("left_wrist", "left_pinky"): "left_arm",
            ("left_wrist", "left_index"): "left_arm",
            ("left_wrist", "left_thumb"): "left_arm",

            # 右臂
            ("right_shoulder", "right_elbow"): "right_arm",
            ("right_elbow", "right_wrist"): "right_arm",
            ("right_wrist", "right_pinky"): "right_arm",
            ("right_wrist", "right_index"): "right_arm",
            ("right_wrist", "right_thumb"): "right_arm",

            # 左腿
            ("left_hip", "left_knee"): "left_leg",
            ("left_knee", "left_ankle"): "left_leg",
            ("left_ankle", "left_heel"): "left_leg",
            ("left_ankle", "left_foot_index"): "left_leg",

            # 右腿
            ("right_hip", "right_knee"): "right_leg",
            ("right_knee", "right_ankle"): "right_leg",
            ("right_ankle", "right_heel"): "right_leg",
            ("right_ankle", "right_foot_index"): "right_leg",
        }

        for (start_name, end_name), group in connection_groups.items():
            start = landmarks.get(start_name)
            end = landmarks.get(end_name)

            if start and end and start.visibility > 0.3 and end.visibility > 0.3:
                start_pt = self._get_landmark_pixel_coords(start, image.shape)
                end_pt = self._get_landmark_pixel_coords(end, image.shape)

                color = self.skeleton_colors.get(group, self.skeleton_color)
                cv2.line(result, start_pt, end_pt, color, self.skeleton_thickness)

        return result

    def draw_metrics(
        self,
        image: np.ndarray,
        metrics: Dict,
        body_type: str = ""
    ) -> np.ndarray:
        """
        在图片上绘制指标信息

        Args:
            image: 原始图片
            metrics: 身体指标字典
            body_type: 体型分类结果

        Returns:
            标注后的图片
        """
        result = image.copy()
        h, w = image.shape[:2]

        # 创建半透明背景
        overlay = result.copy()
        cv2.rectangle(overlay, (10, 10), (300, 200), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, result, 0.4, 0, result)

        # 绘制指标文本
        y_offset = 35
        line_height = 25

        texts = [
            f"Body Type: {body_type}",
            f"Shoulder/Hip: {metrics.get('shoulder_hip_ratio', 0):.4f}",
            f"Waist/Hip: {metrics.get('waist_hip_ratio', 0):.4f}",
            f"Leg/Body: {metrics.get('leg_body_ratio', 0):.4f}",
            f"Symmetry: {metrics.get('body_symmetry', 0):.4f}",
            f"Confidence: {metrics.get('confidence', 0):.2%}"
        ]

        for i, text in enumerate(texts):
            cv2.putText(
                result,
                text,
                (20, y_offset + i * line_height),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

        return result

    def draw_full_analysis(
        self,
        image: np.ndarray,
        landmarks: Dict[str, Landmark],
        metrics: Dict,
        body_type: str = ""
    ) -> np.ndarray:
        """
        绘制完整的分析结果

        Args:
            image: 原始图片
            landmarks: 关键点字典
            metrics: 身体指标
            body_type: 体型分类

        Returns:
            完整标注的图片
        """
        result = image.copy()

        # 绘制骨架
        result = self.draw_skeleton(result, landmarks)

        # 绘制关键点
        result = self.draw_keypoints(result, landmarks, show_visibility=False)

        # 绘制指标
        result = self.draw_metrics(result, metrics, body_type)

        return result

    def create_comparison(
        self,
        original: np.ndarray,
        analyzed: np.ndarray
    ) -> np.ndarray:
        """
        创建原图和分析结果的对比图

        Args:
            original: 原始图片
            analyzed: 分析后的图片

        Returns:
            拼接的对比图
        """
        # 确保两张图片高度一致
        h1, w1 = original.shape[:2]
        h2, w2 = analyzed.shape[:2]

        if h1 != h2:
            # 调整高度
            target_h = min(h1, h2)
            original = cv2.resize(original, (int(w1 * target_h / h1), target_h))
            analyzed = cv2.resize(analyzed, (int(w2 * target_h / h2), target_h))

        # 水平拼接
        return np.hstack([original, analyzed])

    @staticmethod
    def add_watermark(image: np.ndarray, text: str = "Body Analysis") -> np.ndarray:
        """
        添加水印

        Args:
            image: 图片
            text: 水印文字

        Returns:
            添加水印后的图片
        """
        result = image.copy()
        h, w = image.shape[:2]

        # 在右下角添加水印
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1

        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

        x = w - text_w - 10
        y = h - text_h - 10

        cv2.putText(result, text, (x, y), font, font_scale, (200, 200, 200), thickness)

        return result
