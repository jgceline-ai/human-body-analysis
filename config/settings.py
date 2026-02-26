"""
配置参数
"""
import os

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 输入输出目录
INPUT_DIR = os.path.join(PROJECT_ROOT, "input")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

# MediaPipe 配置
MEDIAPIPE_MODEL_COMPLEXITY = 1  # 0, 1, 2 (精度递增，速度递减)
MEDIAPIPE_MIN_DETECTION_CONFIDENCE = 0.5
MEDIAPIPE_MIN_TRACKING_CONFIDENCE = 0.5

# 可视化配置
KEYPOINT_COLOR = (0, 255, 0)  # BGR: 绿色
SKELETON_COLOR = (255, 0, 0)  # BGR: 蓝色
KEYPOINT_RADIUS = 5
SKELETON_THICKNESS = 2

# 体型分类阈值
BODY_TYPE_THRESHOLDS = {
    "shoulder_hip_ratio": {
        "ectomorph": 1.2,  # < 1.2 肩窄
        "mesomorph": 1.4,  # 1.2-1.4 适中
        "endomorph": 1.4   # > 1.4 肩宽（但内胚型通常腰更宽）
    },
    "waist_hip_ratio": {
        "ectomorph": 0.8,  # < 0.8 腰细
        "mesomorph": 0.85,
        "endomorph": 0.9   # > 0.9 腰粗
    }
}

# 支持的图片格式
SUPPORTED_IMAGE_FORMATS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
