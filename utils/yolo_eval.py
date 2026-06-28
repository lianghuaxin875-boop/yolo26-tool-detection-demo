"""YOLO 标注解析、IoU 匹配及 TP/FP/FN/错分类分析。"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _class_name(class_names: Any, class_id: int) -> str:
    if isinstance(class_names, dict):
        return str(
            class_names.get(class_id, class_names.get(str(class_id), class_id))
        )
    try:
        return str(class_names[class_id])
    except (IndexError, KeyError, TypeError):
        return str(class_id)


def _xyxy_to_xywh(box: list[int]) -> list[int]:
    x1, y1, x2, y2 = box
    return [
        int(round((x1 + x2) / 2)),
        int(round((y1 + y2) / 2)),
        max(0, x2 - x1),
        max(0, y2 - y1),
    ]


def parse_yolo_label(
    label_path: Path,
    image_width: int,
    image_height: int,
    class_names: Any,
) -> list[dict[str, Any]]:
    """解析 YOLO txt，并转换为像素 xyxy/xywh 坐标。"""
    if label_path.suffix.lower() != ".txt":
        raise ValueError("标注文件必须是 YOLO 检测格式的 .txt 文件。")
    try:
        content = label_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("标注文件必须使用 UTF-8 编码。") from exc

    ground_truths: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(
                f"标注文件第 {line_number} 行格式错误，应包含 5 个字段。"
            )
        try:
            class_id = int(float(parts[0]))
            center_x, center_y, width, height = map(float, parts[1:])
        except ValueError as exc:
            raise ValueError(f"标注文件第 {line_number} 行包含无效数字。") from exc
        if (
            not all(0 <= value <= 1 for value in (center_x, center_y, width, height))
            or width <= 0
            or height <= 0
        ):
            raise ValueError(
                f"标注文件第 {line_number} 行坐标必须是 0 到 1 的归一化数值。"
            )

        xyxy = [
            max(0, round((center_x - width / 2) * image_width)),
            max(0, round((center_y - height / 2) * image_height)),
            min(image_width, round((center_x + width / 2) * image_width)),
            min(image_height, round((center_y + height / 2) * image_height)),
        ]
        ground_truths.append(
            {
                "id": len(ground_truths) + 1,
                "class_id": class_id,
                "class_name": _class_name(class_names, class_id),
                "bbox_xyxy": xyxy,
                "bbox_xywh": _xyxy_to_xywh(xyxy),
                "bbox": xyxy,
            }
        )
    return ground_truths


def calculate_iou(box_a: list[int], box_b: list[int]) -> float:
    """计算两个 xyxy 框的交并比。"""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def evaluate_detections(
    predictions: list[dict[str, Any]],
    ground_truths: list[dict[str, Any]],
    match_iou: float = 0.5,
) -> dict[str, Any]:
    """按最大 IoU 一对一匹配，分别统计 TP、FP、FN 和错分类。"""
    candidates: list[tuple[float, int, int]] = []
    for prediction_index, prediction in enumerate(predictions):
        for gt_index, ground_truth in enumerate(ground_truths):
            iou = calculate_iou(
                prediction["bbox_xyxy"], ground_truth["bbox_xyxy"]
            )
            if iou >= match_iou:
                candidates.append((iou, prediction_index, gt_index))
    candidates.sort(key=lambda item: item[0], reverse=True)

    matched_predictions: set[int] = set()
    matched_ground_truths: set[int] = set()
    tp_list: list[dict[str, Any]] = []
    misclassification_list: list[dict[str, Any]] = []

    for iou, prediction_index, gt_index in candidates:
        if (
            prediction_index in matched_predictions
            or gt_index in matched_ground_truths
        ):
            continue
        matched_predictions.add(prediction_index)
        matched_ground_truths.add(gt_index)
        prediction = predictions[prediction_index]
        ground_truth = ground_truths[gt_index]
        same_class = prediction["class_id"] == ground_truth["class_id"]
        status = "TP" if same_class else "MISCLASSIFICATION"
        prediction["evaluation_status"] = status
        prediction["matched_iou"] = round(iou, 3)
        prediction["matched_gt_id"] = ground_truth["id"]

        detail = {
            "id": 0,
            "prediction_id": prediction["id"],
            "gt_id": ground_truth["id"],
            "predicted_class": prediction["class_name"],
            "true_class": ground_truth["class_name"],
            "confidence": prediction["confidence"],
            "iou": round(iou, 3),
            "prediction_bbox": prediction["bbox_xyxy"],
            "gt_bbox": ground_truth["bbox_xyxy"],
            "error_type": "TP" if same_class else "错分类",
        }
        target = tp_list if same_class else misclassification_list
        detail["id"] = len(target) + 1
        target.append(detail)

    fp_list: list[dict[str, Any]] = []
    for prediction_index, prediction in enumerate(predictions):
        if prediction_index in matched_predictions:
            continue
        prediction["evaluation_status"] = "FP"
        fp_list.append(
            {
                "id": len(fp_list) + 1,
                "prediction_id": prediction["id"],
                "predicted_class": prediction["class_name"],
                "confidence": prediction["confidence"],
                "prediction_bbox": prediction["bbox_xyxy"],
                "error_type": "误检",
            }
        )

    fn_list: list[dict[str, Any]] = []
    for gt_index, ground_truth in enumerate(ground_truths):
        if gt_index in matched_ground_truths:
            continue
        fn_list.append(
            {
                "id": len(fn_list) + 1,
                "gt_id": ground_truth["id"],
                "true_class": ground_truth["class_name"],
                "gt_bbox": ground_truth["bbox_xyxy"],
                "error_type": "漏检",
            }
        )

    tp = len(tp_list)
    fp = len(fp_list)
    fn = len(fn_list)
    misclassifications = len(misclassification_list)
    precision_denominator = tp + fp + misclassifications
    recall_denominator = tp + fn + misclassifications
    precision = tp / precision_denominator if precision_denominator else 0.0
    recall = tp / recall_denominator if recall_denominator else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    matched_ious = [item["iou"] for item in tp_list]

    return {
        "enabled": True,
        "match_iou": match_iou,
        "ground_truth_count": len(ground_truths),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "misclassifications": misclassifications,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "f1_score": round(f1, 3),
        "avg_match_iou": round(sum(matched_ious) / len(matched_ious), 3)
        if matched_ious
        else 0.0,
        "mean_matched_iou": round(sum(matched_ious) / len(matched_ious), 3)
        if matched_ious
        else 0.0,
        "tp_list": tp_list,
        "fp_list": fp_list,
        "fn_list": fn_list,
        "misclassification_list": misclassification_list,
        "missed_targets": [
            {
                "id": item["gt_id"],
                "class_name": item["true_class"],
                "bbox": item["gt_bbox"],
                "bbox_xyxy": item["gt_bbox"],
                "evaluation_status": "FN",
            }
            for item in fn_list
        ],
    }


def draw_evaluation_image(
    image_path: Path,
    output_path: Path,
    predictions: list[dict[str, Any]],
    evaluation: dict[str, Any],
) -> Path:
    """生成 TP 绿、FP 红、FN 橙、错分类紫的评估结果图。"""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("未安装 opencv-python，无法生成评估图。") from exc

    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError("无法读取原始图片，评估图生成失败。")

    colors = {
        "TP": (60, 210, 90),
        "FP": (60, 60, 255),
        "MISCLASSIFICATION": (210, 80, 190),
        "FN": (0, 165, 255),
    }

    for prediction in predictions:
        status = prediction.get("evaluation_status", "FP")
        color = colors.get(status, colors["FP"])
        x1, y1, x2, y2 = prediction["bbox_xyxy"]
        iou_text = (
            f" IoU {prediction['matched_iou']:.3f}"
            if prediction.get("matched_iou") is not None
            else ""
        )
        status_text = "MISCLASS" if status == "MISCLASSIFICATION" else status
        label = (
            f"{status_text} {prediction['class_name']} "
            f"{prediction['confidence']:.3f}{iou_text}"
        )
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
        cv2.putText(
            image,
            label,
            (x1, max(22, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            2,
            cv2.LINE_AA,
        )

    for item in evaluation["fn_list"]:
        x1, y1, x2, y2 = item["gt_bbox"]
        color = colors["FN"]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
        cv2.putText(
            image,
            f"FN {item['true_class']}",
            (x1, max(22, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            2,
            cv2.LINE_AA,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), image):
        raise RuntimeError("评估结果图片保存失败。")
    return output_path
