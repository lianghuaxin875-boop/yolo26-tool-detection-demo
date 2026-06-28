"""Ultralytics YOLO 单图推理与检测结果序列化。"""

from __future__ import annotations

import threading
from collections import Counter
from pathlib import Path
from typing import Any

from .model_utils import ModelRegistry


_model_registry: ModelRegistry | None = None
_inference_lock = threading.Lock()


def configure_model_registry(registry: ModelRegistry) -> None:
    """由 Flask 应用启动时注入模型注册器。"""
    global _model_registry
    _model_registry = registry


def _registry() -> ModelRegistry:
    if _model_registry is None:
        raise RuntimeError("模型注册器尚未初始化。")
    return _model_registry


def load_model(model_id: str) -> Any:
    """根据模型 id 加载并复用缓存模型。"""
    return _registry().load(model_id)


def get_class_name(names: Any, class_id: int) -> str:
    """兼容 Ultralytics 返回的字典或列表类别映射。"""
    if isinstance(names, dict):
        return str(names.get(class_id, names.get(str(class_id), class_id)))
    try:
        return str(names[class_id])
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


def _serialize_detections(result: Any, model_name: str) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return detections

    names = getattr(result, "names", {})
    for index, box in enumerate(boxes, start=1):
        class_id = int(box.cls[0].detach().cpu().item())
        confidence = float(box.conf[0].detach().cpu().item())
        xyxy = [
            int(round(value))
            for value in box.xyxy[0].detach().cpu().tolist()
        ]
        detections.append(
            {
                "id": index,
                "class_id": class_id,
                "class_name": get_class_name(names, class_id),
                "confidence": round(confidence, 3),
                "bbox_xyxy": xyxy,
                "bbox_xywh": _xyxy_to_xywh(xyxy),
                "bbox": xyxy,
                "model_name": model_name,
                "evaluation_status": "UNASSESSED",
                "matched_iou": None,
            }
        )
    return detections


def predict_image(
    image_path: Path,
    model_id: str,
    conf: float,
    iou: float,
    imgsz: int,
    result_image_path: Path,
) -> dict[str, Any]:
    """运行单图推理并保存带预测框的图片。"""
    model_info = _registry().public_model(model_id)
    model = load_model(model_id)

    with _inference_lock:
        results = model.predict(
            source=str(image_path),
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            verbose=False,
        )
    if not results:
        raise RuntimeError("模型没有返回推理结果。")

    result = results[0]
    detections = _serialize_detections(result, model_info["name"])
    confidences = [item["confidence"] for item in detections]
    class_counts = Counter(item["class_name"] for item in detections)
    speed = getattr(result, "speed", {}) or {}

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "未安装 opencv-python，请先执行 pip install -r requirements.txt。"
        ) from exc

    result_image_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(result_image_path), result.plot()):
        raise RuntimeError("检测结果图片保存失败。")

    orig_height, orig_width = result.orig_shape
    return {
        "detections": detections,
        "result_image_path": result_image_path,
        "inference_time_ms": round(float(speed.get("inference", 0.0)), 1),
        "avg_confidence": round(sum(confidences) / len(confidences), 3)
        if confidences
        else 0.0,
        "max_confidence": round(max(confidences), 3) if confidences else 0.0,
        "min_confidence": round(min(confidences), 3) if confidences else 0.0,
        "num_predictions": len(detections),
        "num_classes": len(class_counts),
        "class_distribution": [
            {"class_name": name, "count": count}
            for name, count in class_counts.most_common()
        ],
        "class_names": getattr(result, "names", {}),
        "image_width": int(orig_width),
        "image_height": int(orig_height),
    }
