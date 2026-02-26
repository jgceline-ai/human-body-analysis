"""
姿态检测模块 - 使用 MediaPipe 检测人体关键点
"""
import cv2
import mediapipe as mp
import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Dict, Any
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import (
    MEDIAPIPE_MODEL_COMPLEXITY,
    MEDIAPIPE_MIN_DETECTION_CONFIDENCE,
    MEDIAPIPE_MIN_TRACKING_CONFIDENCE
)


@dataclass
class Landmark:
    """关键点数据结构"""
    name: str
    x: float  # 归一化坐标 (0-1)
    y: float  # 归一化坐标 (0-1)
    z: float  # 深度信息
    visibility: float  # 可见度 (0-1)


@dataclass
class PoseResult:
    """姿态检测结果"""
    landmarks: Dict[str, Landmark]  # 关键点字典
    image_shape: tuple  # 图片尺寸 (height, width, channels)
    raw_landmarks: Any  # MediaPipe 原始数据


class PoseDetector:
    """
    人体姿态检测器
    使用 MediaPipe Pose 检测33个人体关键点
    """

    # MediaPipe Pose 关键点名称映射
    LANDMARK_NAMES = {
        0: "nose",
        1: "left_eye_inner",
        2: "left_eye",
        3: "left_eye_outer",
        4: "right_eye_inner",
        5: "right_eye",
        6: "right_eye_outer",
        7: "left_ear",
        8: "right_ear",
        9: "mouth_left",
        10: "mouth_right",
        11: "left_shoulder",
        12: "right_shoulder",
        13: "left_elbow",
        14: "right_elbow",
        15: "left_wrist",
        16: "right_wrist",
        17: "left_pinky",
        18: "right_pinky",
        19: "left_index",
        20: "right_index",
        21: "left_thumb",
        22: "right_thumb",
        23: "left_hip",
        24: "right_hip",
        25: "left_knee",
        26: "right_knee",
        27: "left_ankle",
        28: "right_ankle",
        29: "left_heel",
        30: "right_heel",
        31: "left_foot_index",
        32: "right_foot_index"
    }

    def __init__(
        self,
        model_complexity: int = None,
        min_detection_confidence: float = None,
        min_tracking_confidence: float = None
    ):
        """
        初始化姿态检测器

        Args:
            model_complexity: 模型复杂度 (0, 1, 2)
            min_detection_confidence: 检测置信度阈值
            min_tracking_confidence: 跟踪置信度阈值
        """
        self.model_complexity = model_complexity or MEDIAPIPE_MODEL_COMPLEXITY
        self.min_detection_confidence = min_detection_confidence or MEDIAPIPE_MIN_DETECTION_CONFIDENCE
        self.min_tracking_confidence = min_tracking_confidence or MEDIAPIPE_MIN_TRACKING_CONFIDENCE

        # 初始化 MediaPipe Pose
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=self.model_complexity,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence
        )

    def detect(self, image_path: str) -> Optional[PoseResult]:
        """
        检测图片中的人体姿态

        Args:
            image_path: 图片路径

        Returns:
            PoseResult 或 None (如果未检测到人体)
        """
        # 读取图片
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图片: {image_path}")

        # BGR 转 RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 检测姿态
        results = self.pose.process(image_rgb)

        if not results.pose_landmarks:
            return None

        # 转换关键点数据
        landmarks = {}
        for idx, landmark in enumerate(results.pose_landmarks.landmark):
            name = self.LANDMARK_NAMES.get(idx, f"landmark_{idx}")
            landmarks[name] = Landmark(
                name=name,
                x=landmark.x,
                y=landmark.y,
                z=landmark.z,
                visibility=landmark.visibility
            )

        return PoseResult(
            landmarks=landmarks,
            image_shape=image.shape,
            raw_landmarks=results.pose_landmarks
        )

    def detect_from_array(self, image: np.ndarray) -> Optional[PoseResult]:
        """
        从 numpy 数组检测人体姿态

        Args:
            image: BGR 格式的 numpy 数组

        Returns:
            PoseResult 或 None
        """
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.pose.process(image_rgb)

        if not results.pose_landmarks:
            return None

        landmarks = {}
        for idx, landmark in enumerate(results.pose_landmarks.landmark):
            name = self.LANDMARK_NAMES.get(idx, f"landmark_{idx}")
            landmarks[name] = Landmark(
                name=name,
                x=landmark.x,
                y=landmark.y,
                z=landmark.z,
                visibility=landmark.visibility
            )

        return PoseResult(
            landmarks=landmarks,
            image_shape=image.shape,
            raw_landmarks=results.pose_landmarks
        )

    def get_keypoint_coordinates(
        self,
        landmark: Landmark,
        image_shape: tuple
    ) -> tuple:
        """
        获取关键点的像素坐标

        Args:
            landmark: 关键点数据
            image_shape: 图片尺寸 (height, width, channels)

        Returns:
            (x, y) 像素坐标
        """
        height, width = image_shape[:2]
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        return (x, y)

    def close(self):
        """释放资源"""
        self.pose.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# 骨架连接定义 (用于可视化)
SKELETON_CONNECTIONS = [
    # 头部
    ("nose", "left_eye_inner"),
    ("left_eye_inner", "left_eye"),
    ("left_eye", "left_eye_outer"),
    ("nose", "right_eye_inner"),
    ("right_eye_inner", "right_eye"),
    ("right_eye", "right_eye_outer"),
    ("left_eye_outer", "left_ear"),
    ("right_eye_outer", "right_ear"),
    ("mouth_left", "mouth_right"),

    # 躯干
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),

    # 左臂
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("left_wrist", "left_pinky"),
    ("left_wrist", "left_index"),
    ("left_wrist", "left_thumb"),

    # 右臂
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("right_wrist", "right_pinky"),
    ("right_wrist", "right_index"),
    ("right_wrist", "right_thumb"),

    # 左腿
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("left_ankle", "left_heel"),
    ("left_ankle", "left_foot_index"),

    # 右腿
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("right_ankle", "right_heel"),
    ("right_ankle", "right_foot_index"),
]
