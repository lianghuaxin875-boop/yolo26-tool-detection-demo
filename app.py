"""YOLO26 工具识别 Demo 的 Flask 后端入口。"""

from __future__ import annotations

import threading
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import uuid4

from flask import Flask, jsonify, render_template, request, url_for
from werkzeug.utils import secure_filename


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.pt"
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
RESULT_FOLDER = BASE_DIR / "static" / "results"
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}
MAX_UPLOAD_SIZE = 20 * 1024 * 1024
EVALUATION_IOU_THRESHOLD = 0.5

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["RESULT_FOLDER"] = str(RESULT_FOLDER)
app.json.ensure_ascii = False

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
RESULT_FOLDER.mkdir(parents=True, exist_ok=True)

_model: Any | None = None
_model_lock = threading.Lock()
_inference_lock = threading.Lock()


def allowed_file(filename: str) -> bool:
    """检查上传文件是否包含允许的图片扩展名。"""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_model() -> Any:
    """首次推理时加载模型，后续请求复用同一个模型实例。"""
    global _model

    if _model is not None:
        return _model

    with _model_lock:
        if _model is not None:
            return _model

        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"未找到模型文件：{MODEL_PATH}。请将 best.pt 放到项目根目录后重试。"
            )

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "未安装 ultralytics，请先执行 pip install -r requirements.txt。"
            ) from exc

        _model = YOLO(str(MODEL_PATH))
        app.logger.info("YOLO 模型加载完成：%s", MODEL_PATH)
        return _model


def get_class_name(names: Any, class_id: int) -> str:
    """兼容 Ultralytics 返回的字典或列表类别映射。"""
    if isinstance(names, dict):
        return str(names.get(class_id, names.get(str(class_id), class_id)))

    try:
        return str(names[class_id])
    except (IndexError, KeyError, TypeError):
        return str(class_id)


def serialize_detections(result: Any) -> list[dict[str, Any]]:
    """把 Ultralytics Boxes 转换成前端需要的 JSON 数据。"""
    detections: list[dict[str, Any]] = []
    boxes = getattr(result, "boxes", None)

    if boxes is None:
        return detections

    names = getattr(result, "names", {})

    for index, box in enumerate(boxes, start=1):
        class_id = int(box.cls[0].detach().cpu().item())
        confidence = float(box.conf[0].detach().cpu().item())
        coordinates = box.xyxy[0].detach().cpu().tolist()

        detections.append(
            {
                "id": index,
                "class_id": class_id,
                "class_name": get_class_name(names, class_id),
                "confidence": round(confidence, 3),
                "bbox": [int(round(value)) for value in coordinates],
                "evaluation_status": "UNASSESSED",
                "matched_iou": None,
            }
        )

    return detections


def build_detection_statistics(
    detections: list[dict[str, Any]], result: Any
) -> dict[str, Any]:
    """生成无需真实标注也能展示的检测统计。"""
    confidences = [float(item["confidence"]) for item in detections]
    class_counts = Counter(item["class_name"] for item in detections)
    speed = getattr(result, "speed", {}) or {}

    return {
        "target_count": len(detections),
        "class_count": len(class_counts),
        "average_confidence": round(sum(confidences) / len(confidences), 3)
        if confidences
        else 0.0,
        "max_confidence": round(max(confidences), 3) if confidences else 0.0,
        "min_confidence": round(min(confidences), 3) if confidences else 0.0,
        "inference_ms": round(float(speed.get("inference", 0.0)), 1),
        "class_distribution": [
            {"class_name": class_name, "count": count}
            for class_name, count in class_counts.most_common()
        ],
    }


def parse_yolo_labels(
    label_file: Any,
    names: Any,
    image_width: int,
    image_height: int,
) -> list[dict[str, Any]]:
    """解析 YOLO 检测标注：class_id x_center y_center width height。"""
    safe_name = secure_filename(label_file.filename or "")
    if not safe_name.lower().endswith(".txt"):
        raise ValueError("真实标注文件必须是 YOLO 检测格式的 .txt 文件。")

    try:
        content = label_file.read().decode("utf-8-sig")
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
            x_center, y_center, box_width, box_height = map(float, parts[1:])
        except ValueError as exc:
            raise ValueError(f"标注文件第 {line_number} 行包含无效数字。") from exc

        normalized_values = (x_center, y_center, box_width, box_height)
        if (
            not all(0 <= value <= 1 for value in normalized_values)
            or box_width <= 0
            or box_height <= 0
        ):
            raise ValueError(
                f"标注文件第 {line_number} 行坐标必须是 0 到 1 的归一化数值。"
            )

        x1 = max(0, round((x_center - box_width / 2) * image_width))
        y1 = max(0, round((y_center - box_height / 2) * image_height))
        x2 = min(image_width, round((x_center + box_width / 2) * image_width))
        y2 = min(image_height, round((y_center + box_height / 2) * image_height))

        ground_truths.append(
            {
                "id": len(ground_truths) + 1,
                "class_id": class_id,
                "class_name": get_class_name(names, class_id),
                "bbox": [x1, y1, x2, y2],
            }
        )

    return ground_truths


def calculate_iou(box_a: list[int], box_b: list[int]) -> float:
    """计算两个 xyxy 检测框的交并比。"""
    intersection_x1 = max(box_a[0], box_b[0])
    intersection_y1 = max(box_a[1], box_b[1])
    intersection_x2 = min(box_a[2], box_b[2])
    intersection_y2 = min(box_a[3], box_b[3])

    intersection_width = max(0, intersection_x2 - intersection_x1)
    intersection_height = max(0, intersection_y2 - intersection_y1)
    intersection_area = intersection_width * intersection_height

    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union_area = area_a + area_b - intersection_area

    return intersection_area / union_area if union_area > 0 else 0.0


def evaluate_detections(
    detections: list[dict[str, Any]],
    ground_truths: list[dict[str, Any]],
    iou_threshold: float = EVALUATION_IOU_THRESHOLD,
) -> dict[str, Any]:
    """使用类别一致 + IoU 阈值进行一对一贪心匹配。"""
    used_prediction_indexes: set[int] = set()
    matched_ious: list[float] = []
    missed_targets: list[dict[str, Any]] = []

    for ground_truth in ground_truths:
        best_prediction_index: int | None = None
        best_iou = 0.0

        for prediction_index, detection in enumerate(detections):
            if prediction_index in used_prediction_indexes:
                continue
            if detection["class_id"] != ground_truth["class_id"]:
                continue

            iou = calculate_iou(detection["bbox"], ground_truth["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_prediction_index = prediction_index

        if best_prediction_index is not None and best_iou >= iou_threshold:
            used_prediction_indexes.add(best_prediction_index)
            detections[best_prediction_index]["evaluation_status"] = "TP"
            detections[best_prediction_index]["matched_iou"] = round(best_iou, 3)
            matched_ious.append(best_iou)
        else:
            missed_targets.append(
                {
                    **ground_truth,
                    "evaluation_status": "FN",
                }
            )

    for prediction_index, detection in enumerate(detections):
        if prediction_index not in used_prediction_indexes:
            detection["evaluation_status"] = "FP"

    true_positive = len(used_prediction_indexes)
    false_positive = len(detections) - true_positive
    false_negative = len(missed_targets)
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "enabled": True,
        "iou_threshold": iou_threshold,
        "ground_truth_count": len(ground_truths),
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1_score": round(f1_score, 3),
        "mean_matched_iou": round(sum(matched_ious) / len(matched_ious), 3)
        if matched_ious
        else 0.0,
        "missed_targets": missed_targets,
    }


def draw_evaluation_overlays(
    plotted_image: Any,
    detections: list[dict[str, Any]],
    missed_targets: list[dict[str, Any]],
    cv2: Any,
) -> Any:
    """在结果图上用绿色 TP、红色 FP、橙色 FN 标记评估状态。"""
    colors = {
        "TP": (60, 210, 90),
        "FP": (60, 60, 255),
        "FN": (0, 165, 255),
    }

    targets = detections + missed_targets
    for target in targets:
        status = target["evaluation_status"]
        color = colors[status]
        x1, y1, x2, y2 = target["bbox"]
        label = f"{status} {target['class_name']}"

        cv2.rectangle(plotted_image, (x1, y1), (x2, y2), color, 3)
        text_y = max(22, y1 - 8)
        cv2.putText(
            plotted_image,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            color,
            2,
            cv2.LINE_AA,
        )

    return plotted_image


@app.get("/")
def index():
    """渲染现有 YOLO26 前端页面。"""
    return render_template("index.html")


@app.post("/predict")
def predict():
    """接收图片、执行 YOLO 推理并返回检测与可选评估数据。"""
    if "image" not in request.files:
        return jsonify(success=False, message="请求中缺少 image 图片字段。"), 400

    image = request.files["image"]
    if not image.filename:
        return jsonify(success=False, message="未选择需要检测的图片。"), 400

    original_filename = secure_filename(image.filename)
    if not original_filename or not allowed_file(original_filename):
        return (
            jsonify(
                success=False,
                message="仅支持 jpg、jpeg、png、bmp、webp 格式的图片。",
            ),
            400,
        )

    label_file = request.files.get("label")
    extension = Path(original_filename).suffix.lower()
    request_id = uuid4().hex
    upload_filename = f"{request_id}{extension}"
    result_filename = f"{request_id}_result.jpg"
    upload_path = UPLOAD_FOLDER / upload_filename
    result_path = RESULT_FOLDER / result_filename

    try:
        image.save(upload_path)
        model = get_model()

        with _inference_lock:
            prediction_results = model.predict(
                source=str(upload_path),
                conf=0.25,
                iou=0.6,
                imgsz=640,
                verbose=False,
            )

        if not prediction_results:
            raise RuntimeError("模型没有返回推理结果。")

        result = prediction_results[0]
        detections = serialize_detections(result)
        statistics = build_detection_statistics(detections, result)
        evaluation = None

        if label_file and label_file.filename:
            image_height, image_width = result.orig_shape
            ground_truths = parse_yolo_labels(
                label_file,
                getattr(result, "names", {}),
                int(image_width),
                int(image_height),
            )
            evaluation = evaluate_detections(detections, ground_truths)

        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError(
                "未安装 opencv-python，请先执行 pip install -r requirements.txt。"
            ) from exc

        plotted_image = result.plot()
        if evaluation:
            plotted_image = draw_evaluation_overlays(
                plotted_image,
                detections,
                evaluation["missed_targets"],
                cv2,
            )

        if not cv2.imwrite(str(result_path), plotted_image):
            raise RuntimeError("检测结果图片保存失败。")

        target_count = len(detections)
        return jsonify(
            success=True,
            message=f"检测完成，共识别到 {target_count} 个目标",
            result_image=url_for("static", filename=f"results/{result_filename}"),
            detections=detections,
            statistics=statistics,
            evaluation=evaluation,
        )

    except ValueError as exc:
        return jsonify(success=False, message=str(exc)), 400
    except FileNotFoundError as exc:
        app.logger.error("%s", exc)
        return jsonify(success=False, message=str(exc)), 503
    except Exception as exc:
        app.logger.exception("YOLO 推理失败")
        return jsonify(success=False, message=f"模型推理失败：{exc}"), 500


@app.errorhandler(413)
def file_too_large(_error):
    """统一处理超过 Flask 上传上限的请求。"""
    return jsonify(success=False, message="上传文件总大小不能超过 20 MB。"), 413


if __name__ == "__main__":
    if not MODEL_PATH.is_file():
        app.logger.warning(
            "未检测到 %s；页面仍可启动，但 /predict 会返回模型缺失提示。",
            MODEL_PATH,
        )

    # 上传和结果图片会写入项目目录；关闭 reloader，避免请求中途重启。
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
