# Human Body Analysis - 人体形态分析

基于 MediaPipe 的人体形态分析工具，支持从图片中检测人体姿态并分析体型特征。

## 功能特性

- **姿态检测**: 使用 MediaPipe Pose 检测 33 个人体关键点
- **身体指标计算**: 肩宽比、腰臀比、腿身比、身体对称性
- **体型分类**: 外胚型/中胚型/内胚型三种分类
- **可视化输出**: 生成标注关键点和比例的分析图片

## 安装

```bash
# 克隆项目
cd human-body-analysis

# 安装依赖
pip install -r requirements.txt
```

## 使用方法

### 命令行使用

```bash
# 分析单张图片
python src/main.py --input input/person.jpg --output output/result.jpg

# 批量分析目录中的图片
python src/main.py --input input/ --output output/

# 显示详细输出
python src/main.py --input input/person.jpg --verbose
```

### Python API 使用

```python
from src.analyzer.pose_detector import PoseDetector
from src.analyzer.body_metrics import BodyMetrics
from src.analyzer.body_classifier import BodyClassifier

# 初始化检测器
detector = PoseDetector()

# 检测关键点
result = detector.detect("input/person.jpg")
if result:
    # 计算身体指标
    metrics = BodyMetrics(result.landmarks, result.image_shape)
    metrics_dict = metrics.calculate_all()

    # 体型分类
    classifier = BodyClassifier(metrics_dict)
    body_type = classifier.classify()

    print(f"体型分类: {body_type}")
    print(f"身体指标: {metrics_dict}")
```

## 项目结构

```
human-body-analysis/
├── README.md                    # 项目说明
├── requirements.txt             # 依赖文件
├── config/
│   └── settings.py              # 配置参数
├── src/
│   ├── main.py                  # 主程序入口
│   ├── analyzer/
│   │   ├── pose_detector.py     # 姿态检测
│   │   ├── body_metrics.py      # 指标计算
│   │   └── body_classifier.py   # 体型分类
│   └── utils/
│       ├── image_loader.py      # 图像加载
│       └── visualizer.py        # 可视化
├── input/                       # 输入图片
├── output/                      # 输出结果
└── examples/                    # 示例代码
```

## 输出说明

分析完成后会输出：

1. **关键点图片**: 在原图上标注人体骨架和关键点
2. **身体指标数据**:
   - 肩宽比 (Shoulder Width Ratio)
   - 腰臀比 (Waist-Hip Ratio)
   - 腿身比 (Leg-to-Body Ratio)
   - 身体对称性 (Body Symmetry)
3. **体型分类结果**: 外胚型/中胚型/内胚型

## 体型分类说明

| 体型 | 英文 | 特征 |
|------|------|------|
| 外胚型 | Ectomorph | 瘦长型，肩窄、四肢细长 |
| 中胚型 | Mesomorph | 运动型，肩宽、肌肉发达 |
| 内胚型 | Endomorph | 丰满型，圆润、易储存脂肪 |

## 注意事项

- 图片中需要包含完整的人体（从头到脚）
- 正面站立的照片分析效果最佳
- 背景尽量简洁，避免遮挡

## License

MIT License
