#!/usr/bin/env python3
"""
人体形态分析 - 主程序入口

Usage:
    # 分析单张图片
    python src/main.py --input input/person.jpg --output output/result.jpg

    # 批量分析
    python src/main.py --input input/ --output output/

    # 显示详细输出
    python src/main.py --input input/person.jpg --verbose
"""
import argparse
import os
import sys
import cv2

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from config.settings import INPUT_DIR, OUTPUT_DIR
from src.analyzer.pose_detector import PoseDetector
from src.analyzer.body_metrics import BodyMetrics
from src.analyzer.body_classifier import BodyClassifier
from src.utils.image_loader import ImageLoader
from src.utils.visualizer import Visualizer


def analyze_single_image(
    image_path: str,
    output_path: str = None,
    verbose: bool = False,
    detector: PoseDetector = None,
    visualizer: Visualizer = None
) -> dict:
    """
    分析单张图片

    Args:
        image_path: 输入图片路径
        output_path: 输出图片路径
        verbose: 是否显示详细信息
        detector: PoseDetector 实例 (可复用)
        visualizer: Visualizer 实例 (可复用)

    Returns:
        分析结果字典
    """
    # 初始化检测器（如果未提供）
    close_detector = False
    if detector is None:
        detector = PoseDetector()
        close_detector = True

    if visualizer is None:
        visualizer = Visualizer()

    # 检测姿态
    if verbose:
        print(f"\n正在分析: {image_path}")

    result = detector.detect(image_path)

    if result is None:
        print(f"  警告: 未检测到人体")
        if close_detector:
            detector.close()
        return {"success": False, "error": "未检测到人体"}

    # 计算身体指标
    metrics_calculator = BodyMetrics(result.landmarks, result.image_shape)
    metrics = metrics_calculator.calculate_all()

    # 体型分类
    classifier = BodyClassifier(metrics)
    classification = classifier.classify()

    # 生成可视化结果
    if output_path:
        image = cv2.imread(image_path)
        analyzed_image = visualizer.draw_full_analysis(
            image,
            result.landmarks,
            metrics,
            classification.body_type_cn
        )

        # 保存结果
        ImageLoader.save(analyzed_image, output_path)

        if verbose:
            print(f"  结果已保存: {output_path}")

    # 输出结果
    if verbose:
        print(classifier.get_summary())
    else:
        print(f"\n{os.path.basename(image_path)}:")
        print(f"  体型: {classification.body_type_cn} (置信度: {classification.confidence:.2%})")
        print(f"  肩臀比: {metrics['shoulder_hip_ratio']:.4f}")
        print(f"  腰臀比: {metrics['waist_hip_ratio']:.4f}")
        print(f"  腿身比: {metrics['leg_body_ratio']:.4f}")

    # 清理
    if close_detector:
        detector.close()

    return {
        "success": True,
        "image_path": image_path,
        "output_path": output_path,
        "metrics": metrics,
        "classification": {
            "body_type": classification.body_type.value,
            "body_type_cn": classification.body_type_cn,
            "confidence": classification.confidence,
            "scores": classification.scores
        }
    }


def analyze_batch(
    input_dir: str,
    output_dir: str,
    verbose: bool = False
) -> list:
    """
    批量分析目录中的图片

    Args:
        input_dir: 输入目录
        output_dir: 输出目录
        verbose: 是否显示详细信息

    Returns:
        分析结果列表
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 获取图片路径
    loader = ImageLoader(input_dir)
    image_paths = loader.get_image_paths()

    if not image_paths:
        print(f"目录中没有找到图片: {input_dir}")
        return []

    print(f"找到 {len(image_paths)} 张图片")

    # 初始化检测器和可视化工具（复用）
    detector = PoseDetector()
    visualizer = Visualizer()

    results = []
    for image_path in image_paths:
        # 生成输出路径
        filename = os.path.basename(image_path)
        name, ext = os.path.splitext(filename)
        output_path = os.path.join(output_dir, f"{name}_analyzed{ext}")

        # 分析图片
        result = analyze_single_image(
            image_path,
            output_path,
            verbose,
            detector,
            visualizer
        )
        results.append(result)

    # 清理
    detector.close()

    # 统计
    success_count = sum(1 for r in results if r.get("success"))
    print(f"\n分析完成: {success_count}/{len(results)} 张图片成功")

    return results


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="人体形态分析工具 - 分析图片中的人体体型",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 分析单张图片
  python src/main.py --input input/person.jpg --output output/result.jpg

  # 批量分析目录
  python src/main.py --input input/ --output output/

  # 显示详细报告
  python src/main.py --input input/person.jpg --verbose
        """
    )

    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="输入图片路径或目录"
    )

    parser.add_argument(
        "--output", "-o",
        type=str,
        help="输出图片路径或目录"
    )

    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="显示详细输出"
    )

    args = parser.parse_args()

    # 设置默认输出路径
    input_path = args.input
    output_path = args.output

    # 判断是单图还是批量
    if os.path.isfile(input_path):
        # 单图分析
        if output_path is None:
            name, ext = os.path.splitext(os.path.basename(input_path))
            output_path = os.path.join(OUTPUT_DIR, f"{name}_analyzed{ext}")

        analyze_single_image(input_path, output_path, args.verbose)

    elif os.path.isdir(input_path):
        # 批量分析
        if output_path is None:
            output_path = OUTPUT_DIR

        analyze_batch(input_path, output_path, args.verbose)

    else:
        print(f"错误: 输入路径不存在: {input_path}")
        sys.exit(1)


if __name__ == "__main__":
    main()
