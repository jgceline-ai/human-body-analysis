"""
身体指标计算模块 - 计算各种身体比例和指标
"""
import numpy as np
from typing import Dict, Any, Optional
from dataclasses import dataclass

from .pose_detector import Landmark


@dataclass
class BodyMetricsResult:
    """身体指标结果"""
    shoulder_width_ratio: float      # 肩宽比 (肩宽/身高)
    waist_hip_ratio: float           # 腰臀比
    leg_body_ratio: float            # 腿身比 (腿长/身高)
    arm_body_ratio: float            # 臂身比 (臂长/身高)
    body_symmetry: float             # 身体对称性 (0-1, 1为完全对称)
    shoulder_hip_ratio: float        # 肩臀比
    torso_length: float              # 躯干长度 (归一化)
    leg_length: float                # 腿长 (归一化)
    estimated_height: float          # 估计身高 (像素)
    confidence: float                # 检测置信度


class BodyMetrics:
    """
    身体指标计算器
    基于人体关键点计算各种身体比例
    """

    def __init__(self, landmarks: Dict[str, Landmark], image_shape: tuple):
        """
        初始化指标计算器

        Args:
            landmarks: 关键点字典
            image_shape: 图片尺寸 (height, width, channels)
        """
        self.landmarks = landmarks
        self.image_shape = image_shape
        self.height, self.width = image_shape[:2]

    def _get_pixel_coords(self, landmark: Landmark) -> tuple:
        """获取关键点的像素坐标"""
        return (landmark.x * self.width, landmark.y * self.height)

    def _distance(self, p1: tuple, p2: tuple) -> float:
        """计算两点之间的欧氏距离"""
        return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def _get_landmark(self, name: str) -> Optional[Landmark]:
        """获取指定名称的关键点"""
        return self.landmarks.get(name)

    def _calculate_confidence(self) -> float:
        """计算整体检测置信度"""
        key_points = [
            "left_shoulder", "right_shoulder",
            "left_hip", "right_hip",
            "left_knee", "right_knee",
            "left_ankle", "right_ankle"
        ]
        confidences = []
        for name in key_points:
            landmark = self._get_landmark(name)
            if landmark:
                confidences.append(landmark.visibility)

        return np.mean(confidences) if confidences else 0.0

    def calculate_shoulder_width(self) -> float:
        """计算肩宽 (像素)"""
        left = self._get_landmark("left_shoulder")
        right = self._get_landmark("right_shoulder")

        if left and right:
            p1 = self._get_pixel_coords(left)
            p2 = self._get_pixel_coords(right)
            return self._distance(p1, p2)
        return 0.0

    def calculate_hip_width(self) -> float:
        """计算臀宽 (像素)"""
        left = self._get_landmark("left_hip")
        right = self._get_landmark("right_hip")

        if left and right:
            p1 = self._get_pixel_coords(left)
            p2 = self._get_pixel_coords(right)
            return self._distance(p1, p2)
        return 0.0

    def calculate_body_height(self) -> float:
        """估算身体高度 (像素) - 从头到脚"""
        # 使用头顶到脚踝的距离估算身高
        nose = self._get_landmark("nose")
        left_ankle = self._get_landmark("left_ankle")
        right_ankle = self._get_landmark("right_ankle")

        if nose and (left_ankle or right_ankle):
            nose_pos = self._get_pixel_coords(nose)

            # 使用脚踝的中点
            if left_ankle and right_ankle:
                left_pos = self._get_pixel_coords(left_ankle)
                right_pos = self._get_pixel_coords(right_ankle)
                ankle_y = (left_pos[1] + right_pos[1]) / 2
            elif left_ankle:
                ankle_y = self._get_pixel_coords(left_ankle)[1]
            else:
                ankle_y = self._get_pixel_coords(right_ankle)[1]

            # 头顶大约在鼻子上方一点
            head_top_y = nose_pos[1] - self.calculate_shoulder_width() * 0.3

            # 脚底大约在脚踝下方一点
            foot_bottom_y = ankle_y + self.calculate_shoulder_width() * 0.2

            return abs(foot_bottom_y - head_top_y)
        return 0.0

    def calculate_leg_length(self) -> float:
        """计算腿长 (像素) - 从髋到脚踝"""
        left_hip = self._get_landmark("left_hip")
        right_hip = self._get_landmark("right_hip")
        left_ankle = self._get_landmark("left_ankle")
        right_ankle = self._get_landmark("right_ankle")

        if (left_hip or right_hip) and (left_ankle or right_ankle):
            # 髋部中点
            if left_hip and right_hip:
                hip_y = (self._get_pixel_coords(left_hip)[1] +
                        self._get_pixel_coords(right_hip)[1]) / 2
            elif left_hip:
                hip_y = self._get_pixel_coords(left_hip)[1]
            else:
                hip_y = self._get_pixel_coords(right_hip)[1]

            # 脚踝中点
            if left_ankle and right_ankle:
                ankle_y = (self._get_pixel_coords(left_ankle)[1] +
                          self._get_pixel_coords(right_ankle)[1]) / 2
            elif left_ankle:
                ankle_y = self._get_pixel_coords(left_ankle)[1]
            else:
                ankle_y = self._get_pixel_coords(right_ankle)[1]

            # 加上脚踝到脚底的距离
            return abs(ankle_y - hip_y) + self.calculate_shoulder_width() * 0.2
        return 0.0

    def calculate_torso_length(self) -> float:
        """计算躯干长度 (像素) - 从肩到髋"""
        left_shoulder = self._get_landmark("left_shoulder")
        right_shoulder = self._get_landmark("right_shoulder")
        left_hip = self._get_landmark("left_hip")
        right_hip = self._get_landmark("right_hip")

        if (left_shoulder or right_shoulder) and (left_hip or right_hip):
            # 肩部中点
            if left_shoulder and right_shoulder:
                shoulder_y = (self._get_pixel_coords(left_shoulder)[1] +
                             self._get_pixel_coords(right_shoulder)[1]) / 2
            elif left_shoulder:
                shoulder_y = self._get_pixel_coords(left_shoulder)[1]
            else:
                shoulder_y = self._get_pixel_coords(right_shoulder)[1]

            # 髋部中点
            if left_hip and right_hip:
                hip_y = (self._get_pixel_coords(left_hip)[1] +
                        self._get_pixel_coords(right_hip)[1]) / 2
            elif left_hip:
                hip_y = self._get_pixel_coords(left_hip)[1]
            else:
                hip_y = self._get_pixel_coords(right_hip)[1]

            return abs(hip_y - shoulder_y)
        return 0.0

    def calculate_arm_length(self) -> float:
        """计算臂长 (像素) - 平均左右臂长"""
        lengths = []

        for side in ["left", "right"]:
            shoulder = self._get_landmark(f"{side}_shoulder")
            elbow = self._get_landmark(f"{side}_elbow")
            wrist = self._get_landmark(f"{side}_wrist")

            if shoulder and elbow and wrist:
                p1 = self._get_pixel_coords(shoulder)
                p2 = self._get_pixel_coords(elbow)
                p3 = self._get_pixel_coords(wrist)
                lengths.append(self._distance(p1, p2) + self._distance(p2, p3))

        return np.mean(lengths) if lengths else 0.0

    def calculate_waist_width(self) -> float:
        """
        估算腰宽 (像素)
        由于 MediaPipe 没有直接的腰部关键点，使用髋部和肩部的插值估算
        """
        # 使用左右髋部关键点的外侧作为腰宽的近似
        left_hip = self._get_landmark("left_hip")
        right_hip = self._get_landmark("right_hip")

        if left_hip and right_hip:
            p1 = self._get_pixel_coords(left_hip)
            p2 = self._get_pixel_coords(right_hip)
            # 腰宽通常略小于髋宽
            return self._distance(p1, p2) * 0.9
        return 0.0

    def calculate_symmetry(self) -> float:
        """
        计算身体对称性
        比较左右两侧的关键点位置差异
        """
        pairs = [
            ("left_shoulder", "right_shoulder"),
            ("left_elbow", "right_elbow"),
            ("left_wrist", "right_wrist"),
            ("left_hip", "right_hip"),
            ("left_knee", "right_knee"),
            ("left_ankle", "right_ankle")
        ]

        # 计算中轴线 (使用肩部和髋部的中点)
        left_shoulder = self._get_landmark("left_shoulder")
        right_shoulder = self._get_landmark("right_shoulder")

        if not left_shoulder or not right_shoulder:
            return 0.0

        mid_x = (left_shoulder.x + right_shoulder.x) / 2

        # 计算左右对称性
        symmetries = []
        for left_name, right_name in pairs:
            left = self._get_landmark(left_name)
            right = self._get_landmark(right_name)

            if left and right:
                # 计算左右关键点到中轴线的距离差异
                left_dist = abs(left.x - mid_x)
                right_dist = abs(right.x - mid_x)

                if left_dist + right_dist > 0:
                    symmetry = 1 - abs(left_dist - right_dist) / (left_dist + right_dist)
                    symmetries.append(symmetry)

        return np.mean(symmetries) if symmetries else 0.0

    def calculate_all(self) -> Dict[str, Any]:
        """
        计算所有身体指标

        Returns:
            包含所有指标的字典
        """
        body_height = self.calculate_body_height()
        shoulder_width = self.calculate_shoulder_width()
        hip_width = self.calculate_hip_width()
        waist_width = self.calculate_waist_width()
        leg_length = self.calculate_leg_length()
        torso_length = self.calculate_torso_length()
        arm_length = self.calculate_arm_length()

        # 避免除零
        if body_height == 0:
            body_height = 1

        return {
            # 原始尺寸 (像素)
            "estimated_height_px": round(body_height, 2),
            "shoulder_width_px": round(shoulder_width, 2),
            "hip_width_px": round(hip_width, 2),
            "waist_width_px": round(waist_width, 2),
            "leg_length_px": round(leg_length, 2),
            "torso_length_px": round(torso_length, 2),
            "arm_length_px": round(arm_length, 2),

            # 比例指标
            "shoulder_width_ratio": round(shoulder_width / body_height, 4),
            "waist_hip_ratio": round(waist_width / hip_width, 4) if hip_width > 0 else 0,
            "leg_body_ratio": round(leg_length / body_height, 4),
            "arm_body_ratio": round(arm_length / body_height, 4),
            "shoulder_hip_ratio": round(shoulder_width / hip_width, 4) if hip_width > 0 else 0,

            # 归一化长度
            "torso_length_normalized": round(torso_length / body_height, 4),
            "leg_length_normalized": round(leg_length / body_height, 4),

            # 对称性
            "body_symmetry": round(self.calculate_symmetry(), 4),

            # 置信度
            "confidence": round(self._calculate_confidence(), 4)
        }

    def get_metrics_result(self) -> BodyMetricsResult:
        """获取结构化的指标结果"""
        metrics = self.calculate_all()
        return BodyMetricsResult(
            shoulder_width_ratio=metrics["shoulder_width_ratio"],
            waist_hip_ratio=metrics["waist_hip_ratio"],
            leg_body_ratio=metrics["leg_body_ratio"],
            arm_body_ratio=metrics["arm_body_ratio"],
            body_symmetry=metrics["body_symmetry"],
            shoulder_hip_ratio=metrics["shoulder_hip_ratio"],
            torso_length=metrics["torso_length_normalized"],
            leg_length=metrics["leg_length_normalized"],
            estimated_height=metrics["estimated_height_px"],
            confidence=metrics["confidence"]
        )
