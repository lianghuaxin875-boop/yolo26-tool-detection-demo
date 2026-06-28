"""YOLO26 Tool Detection & Evaluation Dashboard V3.0 Flask 入口。"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any
from uuid import uuid4

from flask import Flask, jsonify, render_template, request, send_file, url_for

from utils.file_utils import (
    IMAGE_EXTENSIONS,
    LABEL_EXTENSIONS,
    MAX_IMAGE_BYTES,
    MAX_LABEL_BYTES,
    ensure_project_directories,
    save_upload,
    static_relative_path,
)
from utils.model_utils import ModelRegistry
from utils.report_export import (
    create_batch_report,
    create_batch_zip,
    create_compare_report,
    create_single_report,
)
from utils.yolo_eval import (
    draw_evaluation_image,
    evaluate_detections,
    parse_yolo_label,
)
from utils.yolo_infer import configure_model_registry, predict_image


BASE_DIR = Path(__file__).resolve().parent
REGISTRY_PATH = BASE_DIR / "model_registry.json"
PATHS = ensure_project_directories(BASE_DIR)

app = Flask(__name__)
# 批量请求允许包含多张图片；单文件限制由 save_upload 单独执行。
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
app.json.ensure_ascii = False

MODEL_REGISTRY = ModelRegistry(BASE_DIR, REGISTRY_PATH)
configure_model_registry(MODEL_REGISTRY)

# 当前服务生命周期内的导出数据缓存；后续可替换为数据库或 Redis。
SINGLE_RESULTS: dict[str, dict[str, Any]] = {}
BATCH_RESULTS: dict[str, dict[str, Any]] = {}
COMPARE_RESULTS: dict[str, dict[str, Any]] = {}
RESULT_STORE_LOCK = threading.RLock()

ALLOWED_IMAGE_SIZES = {320, 416, 512, 640, 768, 960}


def _static_url(path: Path | None) -> str | None:
    if path is None:
        return None
    return url_for(
        "static",
        filename=static_relative_path(BASE_DIR, path),
    )


def _parse_float(
    name: str,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    raw = request.form.get(name, str(default))
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是数字。") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} 必须在 {minimum} 到 {maximum} 之间。")
    return value


def _parse_params() -> dict[str, Any]:
    try:
        imgsz = int(request.form.get("imgsz", "640"))
    except (TypeError, ValueError) as exc:
        raise ValueError("imgsz 必须是整数。") from exc
    if imgsz not in ALLOWED_IMAGE_SIZES:
        allowed = "、".join(str(value) for value in sorted(ALLOWED_IMAGE_SIZES))
        raise ValueError(f"imgsz 仅支持：{allowed}。")
    return {
        "conf": _parse_float("conf", 0.25, 0.01, 1.0),
        "iou": _parse_float("iou", 0.60, 0.1, 1.0),
        "imgsz": imgsz,
        "match_iou": _parse_float("match_iou", 0.50, 0.1, 1.0),
    }


def _selected_model_id() -> str:
    model_id = (request.form.get("model_id") or "").strip()
    if not model_id:
        model_id = MODEL_REGISTRY.default_model_id() or ""
    if not model_id:
        raise FileNotFoundError(
            "模型文件未找到。请将 best.pt 或其他权重放入 models/ 文件夹。"
        )
    model = MODEL_REGISTRY.public_model(model_id)
    if not model["available"]:
        raise FileNotFoundError(
            f"模型文件未找到：{model['path']}。请检查 models/ 文件夹。"
        )
    return model_id


def _empty_evaluation() -> dict[str, Any]:
    return {
        "enabled": False,
        "tp_list": [],
        "fp_list": [],
        "fn_list": [],
        "misclassification_list": [],
    }


def _summary_from_inference(
    inference: dict[str, Any],
    evaluation: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "num_predictions": inference["num_predictions"],
        "num_classes": inference["num_classes"],
        "avg_confidence": inference["avg_confidence"],
        "max_confidence": inference["max_confidence"],
        "min_confidence": inference["min_confidence"],
        "class_distribution": inference["class_distribution"],
        "inference_time_ms": inference["inference_time_ms"],
        "gt_count": evaluation["ground_truth_count"] if evaluation else None,
        "tp": evaluation["tp"] if evaluation else None,
        "fp": evaluation["fp"] if evaluation else None,
        "fn": evaluation["fn"] if evaluation else None,
        "misclassifications": evaluation["misclassifications"]
        if evaluation
        else None,
        "precision": evaluation["precision"] if evaluation else None,
        "recall": evaluation["recall"] if evaluation else None,
        "f1": evaluation["f1"] if evaluation else None,
        "avg_match_iou": evaluation["avg_match_iou"] if evaluation else None,
    }


def _legacy_statistics(summary: dict[str, Any]) -> dict[str, Any]:
    """保留旧前端读取字段，确保升级过程中单图检测持续可用。"""
    return {
        "target_count": summary["num_predictions"],
        "class_count": summary["num_classes"],
        "average_confidence": summary["avg_confidence"],
        "max_confidence": summary["max_confidence"],
        "min_confidence": summary["min_confidence"],
        "inference_ms": summary["inference_time_ms"],
        "class_distribution": summary["class_distribution"],
    }


def _process_saved_image(
    image_path: Path,
    label_path: Path | None,
    model_id: str,
    params: dict[str, Any],
    original_name: str,
    job_id: str,
) -> dict[str, Any]:
    """复用单图流程，为单图、批量和模型对比生成统一结果。"""
    safe_model_id = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in model_id
    )
    result_path = PATHS["results"] / f"{job_id}_{safe_model_id}_result.jpg"
    eval_path = PATHS["results"] / f"{job_id}_{safe_model_id}_eval.jpg"

    inference = predict_image(
        image_path=image_path,
        model_id=model_id,
        conf=params["conf"],
        iou=params["iou"],
        imgsz=params["imgsz"],
        result_image_path=result_path,
    )
    evaluation: dict[str, Any] | None = None
    eval_url: str | None = None

    if label_path is not None:
        ground_truths = parse_yolo_label(
            label_path,
            inference["image_width"],
            inference["image_height"],
            inference["class_names"],
        )
        evaluation = evaluate_detections(
            inference["detections"],
            ground_truths,
            params["match_iou"],
        )
        draw_evaluation_image(
            image_path,
            eval_path,
            inference["detections"],
            evaluation,
        )
        eval_url = _static_url(eval_path)

    model = MODEL_REGISTRY.public_model(model_id)
    summary = _summary_from_inference(inference, evaluation)
    return {
        "success": True,
        "image_name": original_name,
        "model": model,
        "params": dict(params),
        "image": {
            "original_url": _static_url(image_path),
            "result_url": _static_url(result_path),
            "eval_url": eval_url,
        },
        "summary": summary,
        "detections": inference["detections"],
        "evaluation": evaluation,
        # 兼容 V2.0 前端字段。
        "result_image": eval_url or _static_url(result_path),
        "statistics": _legacy_statistics(summary),
    }


def _store_single(result_id: str, payload: dict[str, Any]) -> None:
    with RESULT_STORE_LOCK:
        SINGLE_RESULTS[result_id] = payload


def _batch_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [item for item in items if item.get("success")]
    evaluated = [
        item for item in successful if item.get("evaluation") is not None
    ]
    tp = sum(item["summary"]["tp"] or 0 for item in evaluated)
    fp = sum(item["summary"]["fp"] or 0 for item in evaluated)
    fn = sum(item["summary"]["fn"] or 0 for item in evaluated)
    misclassifications = sum(
        item["summary"]["misclassifications"] or 0 for item in evaluated
    )
    precision_denominator = tp + fp + misclassifications
    recall_denominator = tp + fn + misclassifications
    precision = tp / precision_denominator if precision_denominator else 0.0
    recall = tp / recall_denominator if recall_denominator else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    matched_ious = [
        detail["iou"]
        for item in evaluated
        for detail in item["evaluation"]["tp_list"]
    ]
    inference_times = [
        item["summary"]["inference_time_ms"] for item in successful
    ]
    return {
        "total_images": len(items),
        "successful_images": len(successful),
        "failed_images": len(items) - len(successful),
        "evaluated_images": len(evaluated),
        "total_predictions": sum(
            item["summary"]["num_predictions"] for item in successful
        ),
        "total_gt": sum(item["summary"]["gt_count"] or 0 for item in evaluated),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "misclassifications": misclassifications,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "avg_match_iou": round(sum(matched_ious) / len(matched_ious), 3)
        if matched_ious
        else 0.0,
        "avg_inference_time_ms": round(
            sum(inference_times) / len(inference_times), 1
        )
        if inference_times
        else 0.0,
    }


def _comparison_comment(
    summary: dict[str, Any],
    has_label: bool,
) -> str:
    if not has_label:
        return "仅检测，未进行 GT 评估"
    if (summary["misclassifications"] or 0) > max(1, (summary["tp"] or 0) // 4):
        return "相似类别区分不足"
    if (
        (summary["recall"] or 0) >= 0.8
        and (summary["fp"] or 0) > (summary["fn"] or 0)
    ):
        return "召回较强但误检偏多"
    if (summary["precision"] or 0) >= 0.8 and (summary["fn"] or 0) > 0:
        return "检测较保守，存在漏检"
    if (
        (summary["precision"] or 0) >= 0.8
        and (summary["recall"] or 0) >= 0.8
    ):
        return "表现均衡"
    return "仍需结合更多样本评估"


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/models")
def api_models():
    models = MODEL_REGISTRY.list_models()
    return jsonify(
        success=True,
        default_model_id=MODEL_REGISTRY.default_model_id(),
        models=models,
        cached_model_ids=MODEL_REGISTRY.cached_model_ids(),
    )


@app.post("/predict")
@app.post("/api/predict")
def api_predict():
    try:
        image = request.files.get("image")
        if image is None:
            raise ValueError("请求中缺少 image 图片字段。")
        params = _parse_params()
        model_id = _selected_model_id()
        result_id = uuid4().hex
        original_name = image.filename or "image"
        image_path = save_upload(
            image,
            PATHS["uploads"],
            IMAGE_EXTENSIONS,
            MAX_IMAGE_BYTES,
            "图片",
            name_prefix=result_id,
        )
        label = request.files.get("label")
        label_path = (
            save_upload(
                label,
                PATHS["uploads"],
                LABEL_EXTENSIONS,
                MAX_LABEL_BYTES,
                "标注文件",
                name_prefix=f"{result_id}_label",
            )
            if label is not None and label.filename
            else None
        )
        payload = _process_saved_image(
            image_path,
            label_path,
            model_id,
            params,
            original_name,
            result_id,
        )
        payload["result_id"] = result_id
        payload["message"] = (
            f"检测完成，共识别到 {payload['summary']['num_predictions']} 个目标"
        )
        _store_single(result_id, payload)
        return jsonify(payload)
    except (ValueError, KeyError) as exc:
        return jsonify(success=False, message=str(exc)), 400
    except FileNotFoundError as exc:
        return jsonify(success=False, message=str(exc)), 503
    except Exception as exc:
        app.logger.exception("单图推理失败")
        return jsonify(success=False, message=f"模型推理失败：{exc}"), 500


@app.post("/api/batch_predict")
def api_batch_predict():
    try:
        images = [
            item for item in request.files.getlist("images") if item.filename
        ]
        if not images:
            raise ValueError("请至少上传一张图片。")
        params = _parse_params()
        model_id = _selected_model_id()
        labels = [
            item for item in request.files.getlist("labels") if item.filename
        ]
        batch_id = uuid4().hex

        saved_labels: dict[str, Path] = {}
        for index, label in enumerate(labels, start=1):
            label_name = label.filename or f"label_{index}.txt"
            stem = Path(label_name).stem.casefold()
            if stem in saved_labels:
                raise ValueError(f"标注文件基础名重复：{label_name}")
            saved_labels[stem] = save_upload(
                label,
                PATHS["uploads"],
                LABEL_EXTENSIONS,
                MAX_LABEL_BYTES,
                "标注文件",
                name_prefix=f"{batch_id}_label_{index}",
            )

        items: list[dict[str, Any]] = []
        for index, image in enumerate(images, start=1):
            original_name = image.filename or f"image_{index}"
            item_id = f"{batch_id}_{index}"
            try:
                image_path = save_upload(
                    image,
                    PATHS["uploads"],
                    IMAGE_EXTENSIONS,
                    MAX_IMAGE_BYTES,
                    "图片",
                    name_prefix=item_id,
                )
                label_path = saved_labels.get(Path(original_name).stem.casefold())
                item = _process_saved_image(
                    image_path,
                    label_path,
                    model_id,
                    params,
                    original_name,
                    item_id,
                )
                item["item_id"] = item_id
                item["label_matched"] = label_path is not None
                items.append(item)
            except Exception as exc:
                app.logger.exception("批量任务中的图片处理失败：%s", original_name)
                items.append(
                    {
                        "success": False,
                        "item_id": item_id,
                        "image_name": original_name,
                        "message": str(exc),
                    }
                )

        summary = _batch_summary(items)
        payload = {
            "success": bool(summary["successful_images"]),
            "batch_id": batch_id,
            "model": MODEL_REGISTRY.public_model(model_id),
            "params": params,
            "message": (
                f"批量检测完成，成功 {summary['successful_images']} / "
                f"{summary['total_images']} 张"
            ),
            "summary": summary,
            "items": items,
        }
        with RESULT_STORE_LOCK:
            BATCH_RESULTS[batch_id] = payload
        status_code = 200 if payload["success"] else 422
        return jsonify(payload), status_code
    except (ValueError, KeyError) as exc:
        return jsonify(success=False, message=str(exc)), 400
    except FileNotFoundError as exc:
        return jsonify(success=False, message=str(exc)), 503
    except Exception as exc:
        app.logger.exception("批量推理失败")
        return jsonify(success=False, message=f"批量推理失败：{exc}"), 500


@app.post("/api/compare_models")
def api_compare_models():
    try:
        image = request.files.get("image")
        if image is None:
            raise ValueError("请求中缺少 image 图片字段。")
        params = _parse_params()
        model_ids = [
            value.strip()
            for raw in request.form.getlist("model_ids")
            for value in raw.split(",")
            if value.strip()
        ]
        if not model_ids:
            default_id = MODEL_REGISTRY.default_model_id()
            model_ids = [default_id] if default_id else []
        model_ids = list(dict.fromkeys(model_ids))
        if not model_ids:
            raise FileNotFoundError("没有可用模型，无法进行对比。")
        if len(model_ids) > 4:
            raise ValueError("一次最多对比 4 个模型。")

        for model_id in model_ids:
            model = MODEL_REGISTRY.public_model(model_id)
            if not model["available"]:
                raise FileNotFoundError(f"模型文件未找到：{model['path']}。")

        compare_id = uuid4().hex
        original_name = image.filename or "compare_image"
        image_path = save_upload(
            image,
            PATHS["uploads"],
            IMAGE_EXTENSIONS,
            MAX_IMAGE_BYTES,
            "图片",
            name_prefix=compare_id,
        )
        label = request.files.get("label")
        label_path = (
            save_upload(
                label,
                PATHS["uploads"],
                LABEL_EXTENSIONS,
                MAX_LABEL_BYTES,
                "标注文件",
                name_prefix=f"{compare_id}_label",
            )
            if label is not None and label.filename
            else None
        )

        results: list[dict[str, Any]] = []
        for model_id in model_ids:
            result = _process_saved_image(
                image_path,
                label_path,
                model_id,
                params,
                original_name,
                f"{compare_id}_{model_id}",
            )
            result["overall_evaluation"] = _comparison_comment(
                result["summary"],
                label_path is not None,
            )
            results.append(result)

        payload = {
            "success": True,
            "compare_id": compare_id,
            "params": params,
            "message": (
                f"模型对比完成，共运行 {len(results)} 个模型"
                + ("；当前仅有一个可用模型" if len(results) == 1 else "")
            ),
            "results": results,
        }
        with RESULT_STORE_LOCK:
            COMPARE_RESULTS[compare_id] = payload
        return jsonify(payload)
    except (ValueError, KeyError) as exc:
        return jsonify(success=False, message=str(exc)), 400
    except FileNotFoundError as exc:
        return jsonify(success=False, message=str(exc)), 503
    except Exception as exc:
        app.logger.exception("多模型对比失败")
        return jsonify(success=False, message=f"多模型对比失败：{exc}"), 500


@app.get("/api/export/single/<result_id>")
def export_single(result_id: str):
    """导出当前服务生命周期内的单图 Excel 报告。"""
    with RESULT_STORE_LOCK:
        payload = SINGLE_RESULTS.get(result_id)
    if payload is None:
        return jsonify(success=False, message="单图检测结果不存在或已过期。"), 404
    try:
        output_path = PATHS["exports"] / f"single_{result_id}.xlsx"
        create_single_report(payload, output_path)
        return send_file(
            output_path,
            as_attachment=True,
            download_name=f"yolo26_single_{result_id[:8]}.xlsx",
        )
    except Exception as exc:
        app.logger.exception("单图 Excel 导出失败")
        return jsonify(success=False, message=f"Excel 导出失败：{exc}"), 500


@app.get("/api/export/batch/<batch_id>")
def export_batch(batch_id: str):
    """导出批量检测 Excel 报告。"""
    with RESULT_STORE_LOCK:
        payload = BATCH_RESULTS.get(batch_id)
    if payload is None:
        return jsonify(success=False, message="批量检测结果不存在或已过期。"), 404
    try:
        output_path = PATHS["exports"] / f"batch_{batch_id}.xlsx"
        create_batch_report(payload, output_path)
        return send_file(
            output_path,
            as_attachment=True,
            download_name=f"yolo26_batch_{batch_id[:8]}.xlsx",
        )
    except Exception as exc:
        app.logger.exception("批量 Excel 导出失败")
        return jsonify(success=False, message=f"Excel 导出失败：{exc}"), 500


@app.get("/api/export/compare/<compare_id>")
def export_compare(compare_id: str):
    """导出多模型对比 Excel 报告。"""
    with RESULT_STORE_LOCK:
        payload = COMPARE_RESULTS.get(compare_id)
    if payload is None:
        return jsonify(success=False, message="模型对比结果不存在或已过期。"), 404
    try:
        output_path = PATHS["exports"] / f"compare_{compare_id}.xlsx"
        create_compare_report(payload, output_path)
        return send_file(
            output_path,
            as_attachment=True,
            download_name=f"yolo26_compare_{compare_id[:8]}.xlsx",
        )
    except Exception as exc:
        app.logger.exception("模型对比 Excel 导出失败")
        return jsonify(success=False, message=f"Excel 导出失败：{exc}"), 500


@app.get("/api/download/results/<batch_id>")
def download_batch_results(batch_id: str):
    """下载包含图片、JSON 和 Excel 的批量结果 ZIP。"""
    with RESULT_STORE_LOCK:
        payload = BATCH_RESULTS.get(batch_id)
    if payload is None:
        return jsonify(success=False, message="批量检测结果不存在或已过期。"), 404
    try:
        output_path = PATHS["exports"] / f"batch_{batch_id}_results.zip"
        create_batch_zip(payload, BASE_DIR, output_path)
        return send_file(
            output_path,
            as_attachment=True,
            download_name=f"yolo26_batch_{batch_id[:8]}_results.zip",
        )
    except Exception as exc:
        app.logger.exception("批量 ZIP 导出失败")
        return jsonify(success=False, message=f"ZIP 导出失败：{exc}"), 500


@app.errorhandler(413)
def file_too_large(_error: Any):
    return (
        jsonify(success=False, message="本次请求总大小不能超过 200 MB。"),
        413,
    )


if __name__ == "__main__":
    default_model_id = MODEL_REGISTRY.default_model_id()
    if default_model_id:
        app.logger.info("默认模型：%s", default_model_id)
    else:
        app.logger.warning(
            "未检测到可用模型；页面仍可启动，推理接口将返回模型缺失提示。"
        )
    # 运行时会写入 uploads/results/exports，关闭 reloader 避免请求中途重启。
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
