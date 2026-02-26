#!/usr/bin/env python3
"""
基础使用示例

展示如何使用人体形态分析库的 Python API
"""
import os
import sys

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.analyzer.pose_detector import PoseDetector
from src.analyzer.body_metrics import BodyMetrics
from src.analyzer.body_classifier import BodyClassifier
from src.utils.visualizer import Visualizer
from src.utils.image_loader import ImageLoader
import cv2


def basic_analysis_example():
    """基础分析示例"""
    print("=" * 50)
    print("基础分析示例")
    print("=" * 50)

    # 图片路径
    image_path = os.path.join(PROJECT_ROOT, "input", "person.jpg")

    if not os.path.exists(image_path):
        print(f"请先在 {image_path} 放置测试图片")
        return

    # 1. 检测姿态
    print("\n1. 检测人体姿态...")
    with PoseDetector() as detector:
        result = detector.detect(image_path)

        if result is None:
            print("未检测到人体!")
            return

        print(f"   检测到 {len(result.landmarks)} 个关键点")

        # 2. 计算身体指标
        print("\n2. 计算身体指标...")
        metrics_calc = BodyMetrics(result.landmarks, result.image_shape)
        metrics = metrics_calc.calculate_all()

        print(f"   肩臀比: {metrics['shoulder_hip_ratio']:.4f}")
        print(f"   腰臀比: {metrics['waist_hip_ratio']:.4f}")
        print(f"   腿身比: {metrics['leg_body_ratio']:.4f}")
        print(f"   身体对称性: {metrics['body_symmetry']:.4f}")

        # 3. 体型分类
        print("\n3. 体型分类...")
        classifier = BodyClassifier(metrics)
        classification = classifier.classify()

        print(f"   体型: {classification.body_type_cn}")
        print(f"   置信度: {classification.confidence:.2%}")

        # 4. 生成可视化结果
        print("\n4. 生成可视化结果...")
        image = cv2.imread(image_path)
        visualizer = Visualizer()

        analyzed = visualizer.draw_full_analysis(
            image,
            result.landmarks,
            metrics,
            classification.body_type_cn
        )

        output_path = os.path.join(PROJECT_ROOT, "output", "example_result.jpg")
        ImageLoader.save(analyzed, output_path)
        print(f"   结果已保存: {output_path}")

    print("\n" + "=" * 50)
    print("分析完成!")
    print("=" * 50)


def detailed_report_example():
    """详细报告示例"""
    print("\n" + "=" * 50)
    print("详细报告示例")
    print("=" * 50)

    image_path = os.path.join(PROJECT_ROOT, "input", "person.jpg")

    if not os.path.exists(image_path):
        print(f"请先在 {image_path} 放置测试图片")
        return

    with PoseDetector() as detector:
        result = detector.detect(image_path)

        if result is None:
            print("未检测到人体!")
            return

        metrics = BodyMetrics(result.landmarks, result.image_shape).calculate_all()
        classifier = BodyClassifier(metrics)

        # 打印详细报告
        print(classifier.get_summary())


def custom_visualization_example():
    """自定义可视化示例"""
    print("\n" + "=" * 50)
    print("自定义可视化示例")
    print("=" * 50)

    image_path = os.path.join(PROJECT_ROOT, "input", "person.jpg")

    if not os.path.exists(image_path):
        print(f"请先在 {image_path} 放置测试图片")
        return

    # 自定义颜色和大小
    visualizer = Visualizer(
        keypoint_color=(0, 0, 255),      # 红色关键点
        skeleton_color=(0, 255, 255),    # 黄色骨架
        keypoint_radius=8,               # 更大的关键点
        skeleton_thickness=3             # 更粗的骨架线
    )

    with PoseDetector() as detector:
        result = detector.detect(image_path)

        if result is None:
            print("未检测到人体!")
            return

        image = cv2.imread(image_path)

        # 只绘制骨架
        skeleton_only = visualizer.draw_skeleton(image, result.landmarks)

        # 只绘制关键点
        keypoints_only = visualizer.draw_keypoints(image, result.landmarks)

        # 保存
        output_dir = os.path.join(PROJECT_ROOT, "output")
        ImageLoader.save(skeleton_only, os.path.join(output_dir, "skeleton_only.jpg"))
        ImageLoader.save(keypoints_only, os.path.join(output_dir, "keypoints_only.jpg"))

        print(f"骨架图已保存: {os.path.join(output_dir, 'skeleton_only.jpg')}")
        print(f"关键点图已保存: {os.path.join(output_dir, 'keypoints_only.jpg')}")


if __name__ == "__main__":
    # 运行示例
    basic_analysis_example()
    # detailed_report_example()
    # custom_visualization_example()
