"""
体型分类模块 - 基于身体指标进行体型分类
"""
from typing import Dict, Any, Tuple
from dataclasses import dataclass
from enum import Enum
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import BODY_TYPE_THRESHOLDS


class BodyType(Enum):
    """体型类型枚举"""
    ECTOMORPH = "ectomorph"     # 外胚型 - 瘦长型
    MESOMORPH = "mesomorph"     # 中胚型 - 运动型
    ENDOMORPH = "endomorph"     # 内胚型 - 丰满型


@dataclass
class ClassificationResult:
    """分类结果"""
    body_type: BodyType                     # 体型类型
    body_type_cn: str                       # 中文名称
    confidence: float                       # 置信度
    scores: Dict[str, float]                # 各类型得分
    description: str                        # 描述
    characteristics: list                   # 特征列表
    suggestions: list                       # 建议


class BodyClassifier:
    """
    体型分类器
    基于身体比例指标进行体型分类

    三种体型:
    - 外胚型 (Ectomorph): 瘦长型，肩窄、四肢细长、代谢快
    - 中胚型 (Mesomorph): 运动型，肩宽、肌肉发达、易增肌
    - 内胚型 (Endomorph): 丰满型，圆润、易储存脂肪、代谢慢
    """

    # 体型描述信息
    BODY_TYPE_INFO = {
        BodyType.ECTOMORPH: {
            "name_cn": "外胚型",
            "description": "您的体型偏瘦长，肩部较窄，四肢纤细。",
            "characteristics": [
                "骨架较小，肩窄",
                "四肢细长",
                "体脂率较低",
                "新陈代谢较快",
                "增肌相对困难"
            ],
            "suggestions": [
                "增加蛋白质摄入，保证热量盈余",
                "重点进行力量训练",
                "减少有氧运动频率",
                "保证充足睡眠促进恢复"
            ]
        },
        BodyType.MESOMORPH: {
            "name_cn": "中胚型",
            "description": "您的体型匀称健美，肩宽腰细，易于塑造体型。",
            "characteristics": [
                "骨架适中，肩宽",
                "肌肉线条明显",
                "体脂分布均匀",
                "增肌减脂都相对容易",
                "运动表现优秀"
            ],
            "suggestions": [
                "保持均衡的饮食结构",
                "力量训练与有氧结合",
                "可以尝试多种运动项目",
                "注意训练计划的周期性"
            ]
        },
        BodyType.ENDOMORPH: {
            "name_cn": "内胚型",
            "description": "您的体型偏丰满，骨架较大，容易储存能量。",
            "characteristics": [
                "骨架较大，肩圆",
                "容易积累脂肪",
                "新陈代谢较慢",
                "力量基础较好",
                "减脂需要更多耐心"
            ],
            "suggestions": [
                "控制碳水化合物摄入",
                "增加有氧运动频率",
                "保持力量训练维持肌肉",
                "注意饮食的时机控制"
            ]
        }
    }

    def __init__(self, metrics: Dict[str, Any]):
        """
        初始化分类器

        Args:
            metrics: 身体指标字典 (来自 BodyMetrics.calculate_all())
        """
        self.metrics = metrics
        self.thresholds = BODY_TYPE_THRESHOLDS

    def _calculate_ectomorph_score(self) -> float:
        """
        计算外胚型得分
        特征: 肩窄、腰臀比低、腿身比高
        """
        score = 0.0
        count = 0

        # 肩臀比低 -> 外胚型
        shoulder_hip_ratio = self.metrics.get("shoulder_hip_ratio", 0)
        if shoulder_hip_ratio > 0:
            if shoulder_hip_ratio < 1.2:
                score += 1.0
            elif shoulder_hip_ratio < 1.3:
                score += 0.5
            count += 1

        # 腰臀比低 -> 外胚型
        waist_hip_ratio = self.metrics.get("waist_hip_ratio", 0)
        if waist_hip_ratio > 0:
            if waist_hip_ratio < 0.75:
                score += 1.0
            elif waist_hip_ratio < 0.8:
                score += 0.5
            count += 1

        # 腿身比高 -> 外胚型
        leg_body_ratio = self.metrics.get("leg_body_ratio", 0)
        if leg_body_ratio > 0:
            if leg_body_ratio > 0.55:
                score += 1.0
            elif leg_body_ratio > 0.5:
                score += 0.5
            count += 1

        return score / count if count > 0 else 0.0

    def _calculate_mesomorph_score(self) -> float:
        """
        计算中胚型得分
        特征: 肩宽适中、腰臀比适中、身体对称性好
        """
        score = 0.0
        count = 0

        # 肩臀比适中 -> 中胚型
        shoulder_hip_ratio = self.metrics.get("shoulder_hip_ratio", 0)
        if shoulder_hip_ratio > 0:
            if 1.3 <= shoulder_hip_ratio <= 1.5:
                score += 1.0
            elif 1.2 <= shoulder_hip_ratio <= 1.6:
                score += 0.5
            count += 1

        # 腰臀比适中 -> 中胚型
        waist_hip_ratio = self.metrics.get("waist_hip_ratio", 0)
        if waist_hip_ratio > 0:
            if 0.75 <= waist_hip_ratio <= 0.85:
                score += 1.0
            elif 0.7 <= waist_hip_ratio <= 0.9:
                score += 0.5
            count += 1

        # 身体对称性好 -> 中胚型
        body_symmetry = self.metrics.get("body_symmetry", 0)
        if body_symmetry > 0:
            if body_symmetry > 0.9:
                score += 1.0
            elif body_symmetry > 0.8:
                score += 0.5
            count += 1

        return score / count if count > 0 else 0.0

    def _calculate_endomorph_score(self) -> float:
        """
        计算内胚型得分
        特征: 肩宽但腰更宽、腰臀比高、腿身比低
        """
        score = 0.0
        count = 0

        # 肩臀比虽然可能高，但腰臀比也高 -> 内胚型
        waist_hip_ratio = self.metrics.get("waist_hip_ratio", 0)
        if waist_hip_ratio > 0:
            if waist_hip_ratio > 0.9:
                score += 1.0
            elif waist_hip_ratio > 0.85:
                score += 0.5
            count += 1

        # 腿身比低 -> 内胚型
        leg_body_ratio = self.metrics.get("leg_body_ratio", 0)
        if leg_body_ratio > 0:
            if leg_body_ratio < 0.45:
                score += 1.0
            elif leg_body_ratio < 0.5:
                score += 0.5
            count += 1

        # 躯干比例高 -> 内胚型
        torso_length = self.metrics.get("torso_length_normalized", 0)
        if torso_length > 0:
            if torso_length > 0.35:
                score += 0.5
            count += 1

        return score / count if count > 0 else 0.0

    def classify(self) -> ClassificationResult:
        """
        进行体型分类

        Returns:
            ClassificationResult 包含分类结果和详细信息
        """
        # 计算各类型得分
        ectomorph_score = self._calculate_ectomorph_score()
        mesomorph_score = self._calculate_mesomorph_score()
        endomorph_score = self._calculate_endomorph_score()

        scores = {
            BodyType.ECTOMORPH.value: round(ectomorph_score, 4),
            BodyType.MESOMORPH.value: round(mesomorph_score, 4),
            BodyType.ENDOMORPH.value: round(endomorph_score, 4)
        }

        # 选择得分最高的类型
        max_score = max(ectomorph_score, mesomorph_score, endomorph_score)

        if max_score == ectomorph_score:
            body_type = BodyType.ECTOMORPH
        elif max_score == mesomorph_score:
            body_type = BodyType.MESOMORPH
        else:
            body_type = BodyType.ENDOMORPH

        # 计算置信度
        total_score = ectomorph_score + mesomorph_score + endomorph_score
        confidence = max_score / total_score if total_score > 0 else 0.0

        # 获取体型信息
        info = self.BODY_TYPE_INFO[body_type]

        return ClassificationResult(
            body_type=body_type,
            body_type_cn=info["name_cn"],
            confidence=round(confidence, 4),
            scores=scores,
            description=info["description"],
            characteristics=info["characteristics"],
            suggestions=info["suggestions"]
        )

    def get_summary(self) -> str:
        """
        获取分类摘要文本

        Returns:
            分类结果的文本摘要
        """
        result = self.classify()

        summary = f"""
========================================
体型分析报告
========================================

【体型分类】{result.body_type_cn} ({result.body_type.value})
【置信度】{result.confidence:.2%}

【各类型得分】
  - 外胚型: {result.scores['ectomorph']:.4f}
  - 中胚型: {result.scores['mesomorph']:.4f}
  - 内胚型: {result.scores['endomorph']:.4f}

【身体指标】
  - 肩臀比: {self.metrics.get('shoulder_hip_ratio', 0):.4f}
  - 腰臀比: {self.metrics.get('waist_hip_ratio', 0):.4f}
  - 腿身比: {self.metrics.get('leg_body_ratio', 0):.4f}
  - 身体对称性: {self.metrics.get('body_symmetry', 0):.4f}

【描述】{result.description}

【特征】
"""
        for char in result.characteristics:
            summary += f"  • {char}\n"

        summary += "\n【建议】\n"
        for sug in result.suggestions:
            summary += f"  • {sug}\n"

        summary += "========================================\n"

        return summary
