"""使用 openpyxl 生成单图、批量、多模型 Excel 报告与结果 ZIP。"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.chart.series import SeriesLabel
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet


TITLE_FILL = PatternFill("solid", fgColor="08182C")
HEADER_FILL = PatternFill("solid", fgColor="155E75")
SECTION_FILL = PatternFill("solid", fgColor="172554")
ACCENT_FILL = PatternFill("solid", fgColor="0E7490")
TITLE_FONT = Font(name="Aptos Display", size=16, bold=True, color="E0F2FE")
HEADER_FONT = Font(name="Aptos", size=10, bold=True, color="FFFFFF")
BODY_FONT = Font(name="Aptos", size=10, color="1F2937")
LABEL_FONT = Font(name="Aptos", size=10, bold=True, color="164E63")
THIN_BORDER = Border(bottom=Side(style="thin", color="D7E3F0"))


def _display(value: Any) -> Any:
    if value is None:
        return "未评估"
    if isinstance(value, (list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return value


def _new_workbook() -> Workbook:
    workbook = Workbook()
    workbook.remove(workbook.active)
    workbook.properties.creator = "YOLO26 Tool Detection Dashboard"
    workbook.properties.title = "YOLO26 Detection & Evaluation Report"
    workbook.properties.subject = "目标检测与模型评估"
    return workbook


def _style_title(sheet: Worksheet, title: str, columns: int) -> None:
    last_column = get_column_letter(max(2, columns))
    sheet.merge_cells(f"A1:{last_column}1")
    cell = sheet["A1"]
    cell.value = title
    cell.fill = TITLE_FILL
    cell.font = TITLE_FONT
    cell.alignment = Alignment(horizontal="left", vertical="center")
    sheet.row_dimensions[1].height = 30
    sheet.sheet_view.showGridLines = False


def _style_header(sheet: Worksheet, row: int, columns: int) -> None:
    for cell in sheet[row][:columns]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")
    sheet.row_dimensions[row].height = 23


def _style_body(sheet: Worksheet, start_row: int, end_row: int, columns: int) -> None:
    for row in sheet.iter_rows(
        min_row=start_row,
        max_row=max(start_row, end_row),
        min_col=1,
        max_col=columns,
    ):
        for cell in row:
            cell.font = BODY_FONT
            cell.border = THIN_BORDER
            cell.alignment = Alignment(
                vertical="top",
                wrap_text=isinstance(cell.value, str) and len(cell.value) > 28,
            )
            if isinstance(cell.value, float):
                cell.number_format = "0.000"


def _auto_width(sheet: Worksheet, max_width: int = 48) -> None:
    for column_cells in sheet.columns:
        width = 10
        for cell in column_cells:
            if cell.value is not None:
                width = max(width, min(max_width, len(str(cell.value)) + 2))
        sheet.column_dimensions[get_column_letter(column_cells[0].column)].width = width


def _add_table_sheet(
    workbook: Workbook,
    name: str,
    title: str,
    headers: list[str],
    rows: Iterable[Iterable[Any]],
) -> Worksheet:
    sheet = workbook.create_sheet(name)
    _style_title(sheet, title, len(headers))
    sheet.append([])
    sheet.append(headers)
    data_rows = [list(map(_display, row)) for row in rows]
    for row in data_rows:
        sheet.append(row)
    _style_header(sheet, 3, len(headers))
    _style_body(sheet, 4, 3 + len(data_rows), len(headers))
    sheet.freeze_panes = "A4"
    if data_rows:
        sheet.auto_filter.ref = f"A3:{get_column_letter(len(headers))}{3 + len(data_rows)}"
    _auto_width(sheet)
    return sheet


def _add_key_value_sheet(
    workbook: Workbook,
    name: str,
    title: str,
    rows: list[tuple[str, Any]],
) -> tuple[Worksheet, dict[str, int]]:
    sheet = workbook.create_sheet(name)
    _style_title(sheet, title, 8)
    sheet["A3"] = "指标"
    sheet["B3"] = "数值"
    _style_header(sheet, 3, 2)
    row_indexes: dict[str, int] = {}
    for label, value in rows:
        sheet.append([label, _display(value)])
        row_indexes[label] = sheet.max_row
    _style_body(sheet, 4, sheet.max_row, 2)
    for row in range(4, sheet.max_row + 1):
        sheet.cell(row, 1).font = LABEL_FONT
    sheet.freeze_panes = "A4"
    sheet.column_dimensions["A"].width = 26
    sheet.column_dimensions["B"].width = 24
    return sheet, row_indexes


def _add_metric_chart(
    sheet: Worksheet,
    title: str,
    start_row: int,
    end_row: int,
    anchor: str,
    color: str,
) -> None:
    if end_row < start_row:
        return
    chart = BarChart()
    chart.type = "col"
    chart.style = 10
    chart.title = title
    chart.y_axis.title = "Value"
    chart.height = 7.2
    chart.width = 11.5
    data = Reference(sheet, min_col=2, min_row=start_row, max_row=end_row)
    categories = Reference(sheet, min_col=1, min_row=start_row, max_row=end_row)
    chart.add_data(data, titles_from_data=False)
    chart.set_categories(categories)
    chart.legend = None
    if chart.series:
        chart.series[0].graphicalProperties.solidFill = color
        chart.series[0].graphicalProperties.line.solidFill = color
    sheet.add_chart(chart, anchor)


def _params_rows(payload: dict[str, Any]) -> list[list[Any]]:
    return [[key, value] for key, value in (payload.get("params") or {}).items()]


def _detection_rows(
    detections: Iterable[dict[str, Any]],
    image_name: str = "",
) -> list[list[Any]]:
    rows = []
    for item in detections:
        rows.append(
            [
                image_name,
                item.get("id"),
                item.get("model_name"),
                item.get("class_id"),
                item.get("class_name"),
                item.get("confidence"),
                item.get("bbox_xyxy") or item.get("bbox"),
                item.get("bbox_xywh"),
                item.get("evaluation_status"),
                item.get("matched_iou"),
            ]
        )
    return rows


def _tp_rows(items: Iterable[dict[str, Any]], image_name: str = "") -> list[list[Any]]:
    return [
        [
            image_name,
            item.get("id"),
            item.get("predicted_class"),
            item.get("true_class"),
            item.get("confidence"),
            item.get("iou"),
            item.get("prediction_bbox"),
            item.get("gt_bbox"),
        ]
        for item in items
    ]


def _fp_rows(items: Iterable[dict[str, Any]], image_name: str = "") -> list[list[Any]]:
    return [
        [
            image_name,
            item.get("id"),
            item.get("predicted_class"),
            item.get("confidence"),
            item.get("prediction_bbox"),
            item.get("error_type"),
        ]
        for item in items
    ]


def _fn_rows(items: Iterable[dict[str, Any]], image_name: str = "") -> list[list[Any]]:
    return [
        [
            image_name,
            item.get("id"),
            item.get("true_class"),
            item.get("gt_bbox"),
            item.get("error_type"),
        ]
        for item in items
    ]


def _misclassification_rows(
    items: Iterable[dict[str, Any]],
    image_name: str = "",
) -> list[list[Any]]:
    return [
        [
            image_name,
            item.get("id"),
            item.get("predicted_class"),
            item.get("true_class"),
            item.get("confidence"),
            item.get("iou"),
            item.get("prediction_bbox"),
            item.get("gt_bbox"),
            item.get("error_type"),
        ]
        for item in items
    ]


def create_single_report(payload: dict[str, Any], output_path: Path) -> Path:
    """生成包含 7 个工作表的单图检测报告。"""
    workbook = _new_workbook()
    summary = payload["summary"]
    model = payload["model"]
    summary_rows = [
        ("结果 ID", payload.get("result_id")),
        ("图片名称", payload.get("image_name")),
        ("模型名称", model.get("name")),
        ("模型标签", model.get("tag")),
        ("检测目标数", summary.get("num_predictions")),
        ("检测类别数", summary.get("num_classes")),
        ("平均置信度", summary.get("avg_confidence")),
        ("推理耗时(ms)", summary.get("inference_time_ms")),
        ("GT 目标数", summary.get("gt_count")),
        ("TP", summary.get("tp")),
        ("FP", summary.get("fp")),
        ("FN", summary.get("fn")),
        ("错分类", summary.get("misclassifications")),
        ("Precision", summary.get("precision")),
        ("Recall", summary.get("recall")),
        ("F1", summary.get("f1")),
        ("平均匹配 IoU", summary.get("avg_match_iou")),
    ]
    summary_sheet, indexes = _add_key_value_sheet(
        workbook,
        "Summary",
        "YOLO26 单图检测与评估摘要",
        summary_rows,
    )
    _add_metric_chart(
        summary_sheet,
        "TP / FP / FN / Misclassification",
        indexes["TP"],
        indexes["错分类"],
        "D3",
        "0E7490",
    )
    _add_metric_chart(
        summary_sheet,
        "Precision / Recall / F1",
        indexes["Precision"],
        indexes["F1"],
        "D18",
        "7C3AED",
    )

    _add_table_sheet(
        workbook,
        "Detections",
        "检测目标明细",
        ["图片", "序号", "模型", "类别 ID", "类别名称", "置信度", "bbox xyxy", "bbox xywh", "判定", "匹配 IoU"],
        _detection_rows(payload.get("detections") or [], payload.get("image_name", "")),
    )
    evaluation = payload.get("evaluation") or {}
    _add_table_sheet(
        workbook,
        "TP_Details",
        "TP 正确检测明细",
        ["图片", "序号", "预测类别", "真实类别", "置信度", "IoU", "预测 bbox", "GT bbox"],
        _tp_rows(evaluation.get("tp_list") or [], payload.get("image_name", "")),
    )
    _add_table_sheet(
        workbook,
        "FP_Details",
        "FP 误检明细",
        ["图片", "序号", "预测类别", "置信度", "预测 bbox", "错误类型"],
        _fp_rows(evaluation.get("fp_list") or [], payload.get("image_name", "")),
    )
    _add_table_sheet(
        workbook,
        "FN_Details",
        "FN 漏检明细",
        ["图片", "序号", "真实类别", "GT bbox", "错误类型"],
        _fn_rows(evaluation.get("fn_list") or [], payload.get("image_name", "")),
    )
    _add_table_sheet(
        workbook,
        "Misclassifications",
        "错分类明细",
        ["图片", "序号", "预测类别", "真实类别", "置信度", "IoU", "预测 bbox", "GT bbox", "错误类型"],
        _misclassification_rows(
            evaluation.get("misclassification_list") or [],
            payload.get("image_name", ""),
        ),
    )
    _add_table_sheet(
        workbook,
        "Params",
        "推理与评估参数",
        ["参数", "数值"],
        _params_rows(payload),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_path)
    return output_path


def create_batch_report(payload: dict[str, Any], output_path: Path) -> Path:
    """生成包含 7 个工作表的批量检测报告。"""
    workbook = _new_workbook()
    summary = payload["summary"]
    summary_rows = [
        ("批次 ID", payload.get("batch_id")),
        ("模型名称", payload.get("model", {}).get("name")),
        ("图片总数", summary.get("total_images")),
        ("成功图片数", summary.get("successful_images")),
        ("失败图片数", summary.get("failed_images")),
        ("已评估图片数", summary.get("evaluated_images")),
        ("总预测目标数", summary.get("total_predictions")),
        ("总 GT 数", summary.get("total_gt")),
        ("TP", summary.get("tp")),
        ("FP", summary.get("fp")),
        ("FN", summary.get("fn")),
        ("错分类", summary.get("misclassifications")),
        ("Precision", summary.get("precision")),
        ("Recall", summary.get("recall")),
        ("F1", summary.get("f1")),
        ("平均匹配 IoU", summary.get("avg_match_iou")),
        ("平均推理耗时(ms)", summary.get("avg_inference_time_ms")),
    ]
    summary_sheet, indexes = _add_key_value_sheet(
        workbook,
        "Batch_Summary",
        "YOLO26 批量检测汇总",
        summary_rows,
    )
    _add_metric_chart(
        summary_sheet,
        "TP / FP / FN / Misclassification",
        indexes["TP"],
        indexes["错分类"],
        "D3",
        "0E7490",
    )
    _add_metric_chart(
        summary_sheet,
        "Precision / Recall / F1",
        indexes["Precision"],
        indexes["F1"],
        "D18",
        "7C3AED",
    )

    image_rows: list[list[Any]] = []
    all_detections: list[list[Any]] = []
    all_fp: list[list[Any]] = []
    all_fn: list[list[Any]] = []
    all_misclassifications: list[list[Any]] = []
    for item in payload.get("items") or []:
        if not item.get("success"):
            image_rows.append(
                [item.get("image_name"), "失败", item.get("message"), "", "", "", "", "", "", "", "", "", ""]
            )
            continue
        item_summary = item["summary"]
        image_rows.append(
            [
                item.get("image_name"),
                "成功",
                item.get("model", {}).get("name"),
                item_summary.get("num_predictions"),
                item_summary.get("gt_count"),
                item_summary.get("tp"),
                item_summary.get("fp"),
                item_summary.get("fn"),
                item_summary.get("misclassifications"),
                item_summary.get("precision"),
                item_summary.get("recall"),
                item_summary.get("f1"),
                item_summary.get("avg_match_iou"),
                item_summary.get("inference_time_ms"),
            ]
        )
        image_name = item.get("image_name", "")
        all_detections.extend(_detection_rows(item.get("detections") or [], image_name))
        evaluation = item.get("evaluation") or {}
        all_fp.extend(_fp_rows(evaluation.get("fp_list") or [], image_name))
        all_fn.extend(_fn_rows(evaluation.get("fn_list") or [], image_name))
        all_misclassifications.extend(
            _misclassification_rows(
                evaluation.get("misclassification_list") or [],
                image_name,
            )
        )

    _add_table_sheet(
        workbook,
        "Image_Details",
        "逐图检测与评估结果",
        ["图片名", "状态", "模型/错误", "检测目标", "GT", "TP", "FP", "FN", "错分类", "Precision", "Recall", "F1", "平均 IoU", "推理耗时(ms)"],
        image_rows,
    )
    _add_table_sheet(
        workbook,
        "All_Detections",
        "全部检测目标",
        ["图片", "序号", "模型", "类别 ID", "类别名称", "置信度", "bbox xyxy", "bbox xywh", "判定", "匹配 IoU"],
        all_detections,
    )
    _add_table_sheet(
        workbook,
        "All_FP",
        "全部误检",
        ["图片", "序号", "预测类别", "置信度", "预测 bbox", "错误类型"],
        all_fp,
    )
    _add_table_sheet(
        workbook,
        "All_FN",
        "全部漏检",
        ["图片", "序号", "真实类别", "GT bbox", "错误类型"],
        all_fn,
    )
    _add_table_sheet(
        workbook,
        "All_Misclassifications",
        "全部错分类",
        ["图片", "序号", "预测类别", "真实类别", "置信度", "IoU", "预测 bbox", "GT bbox", "错误类型"],
        all_misclassifications,
    )
    _add_table_sheet(
        workbook,
        "Params",
        "批量推理与评估参数",
        ["参数", "数值"],
        _params_rows(payload),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_path)
    return output_path


def create_compare_report(payload: dict[str, Any], output_path: Path) -> Path:
    """生成包含 5 个工作表的多模型对比报告。"""
    workbook = _new_workbook()
    results = payload.get("results") or []
    compare_rows = [
        [
            result["model"]["name"],
            result["model"].get("tag"),
            result["summary"].get("precision"),
            result["summary"].get("recall"),
            result["summary"].get("f1"),
            result["summary"].get("tp"),
            result["summary"].get("fp"),
            result["summary"].get("fn"),
            result["summary"].get("misclassifications"),
            result["summary"].get("avg_match_iou"),
            result["summary"].get("num_predictions"),
            result["summary"].get("inference_time_ms"),
            result.get("overall_evaluation"),
        ]
        for result in results
    ]
    summary_sheet = _add_table_sheet(
        workbook,
        "Compare_Summary",
        "YOLO26 多模型对比摘要",
        ["模型", "标签", "Precision", "Recall", "F1", "TP", "FP", "FN", "错分类", "平均 IoU", "检测目标", "推理耗时(ms)", "综合评价"],
        compare_rows,
    )
    if compare_rows:
        metric_chart = BarChart()
        metric_chart.type = "col"
        metric_chart.title = "Precision / Recall / F1 by Model"
        metric_chart.height = 7.5
        metric_chart.width = 13
        metric_chart.add_data(
            Reference(summary_sheet, min_col=3, max_col=5, min_row=3, max_row=3 + len(compare_rows)),
            titles_from_data=True,
        )
        metric_chart.set_categories(
            Reference(summary_sheet, min_col=1, min_row=4, max_row=3 + len(compare_rows))
        )
        for series, label in zip(
            metric_chart.series,
            ("Precision", "Recall", "F1"),
        ):
            series.tx = SeriesLabel(v=label)
        summary_sheet.add_chart(metric_chart, "O3")

        count_chart = BarChart()
        count_chart.type = "col"
        count_chart.title = "TP / FP / FN / Misclassification by Model"
        count_chart.height = 7.5
        count_chart.width = 13
        count_chart.add_data(
            Reference(summary_sheet, min_col=6, max_col=9, min_row=3, max_row=3 + len(compare_rows)),
            titles_from_data=True,
        )
        count_chart.set_categories(
            Reference(summary_sheet, min_col=1, min_row=4, max_row=3 + len(compare_rows))
        )
        for series, label in zip(
            count_chart.series,
            ("TP", "FP", "FN", "Misclassification"),
        ):
            series.tx = SeriesLabel(v=label)
        summary_sheet.add_chart(count_chart, "O19")

    model_rows = []
    detections_rows: list[list[Any]] = []
    evaluation_rows: list[list[Any]] = []
    for result in results:
        model = result["model"]
        metrics = model.get("metrics") or {}
        model_rows.append(
            [
                model.get("id"),
                model.get("name"),
                model.get("tag"),
                model.get("available"),
                model.get("path"),
                model.get("description"),
                metrics.get("precision"),
                metrics.get("recall"),
                metrics.get("map50"),
                metrics.get("map5095"),
            ]
        )
        detections_rows.extend(
            _detection_rows(result.get("detections") or [], result.get("image_name", ""))
        )
        evaluation = result.get("evaluation") or {}
        for item in evaluation.get("tp_list") or []:
            evaluation_rows.append(
                [model.get("name"), "TP", item.get("predicted_class"), item.get("true_class"), item.get("confidence"), item.get("iou"), item.get("prediction_bbox"), item.get("gt_bbox")]
            )
        for item in evaluation.get("fp_list") or []:
            evaluation_rows.append(
                [model.get("name"), "FP", item.get("predicted_class"), "", item.get("confidence"), "", item.get("prediction_bbox"), ""]
            )
        for item in evaluation.get("fn_list") or []:
            evaluation_rows.append(
                [model.get("name"), "FN", "", item.get("true_class"), "", "", "", item.get("gt_bbox")]
            )
        for item in evaluation.get("misclassification_list") or []:
            evaluation_rows.append(
                [model.get("name"), "错分类", item.get("predicted_class"), item.get("true_class"), item.get("confidence"), item.get("iou"), item.get("prediction_bbox"), item.get("gt_bbox")]
            )

    _add_table_sheet(
        workbook,
        "Model_Details",
        "模型注册信息与训练指标",
        ["模型 ID", "模型名称", "标签", "可用", "路径", "说明", "训练 Precision", "训练 Recall", "mAP50", "mAP50-95"],
        model_rows,
    )
    _add_table_sheet(
        workbook,
        "Detections_By_Model",
        "各模型检测明细",
        ["图片", "序号", "模型", "类别 ID", "类别名称", "置信度", "bbox xyxy", "bbox xywh", "判定", "匹配 IoU"],
        detections_rows,
    )
    _add_table_sheet(
        workbook,
        "Evaluation_By_Model",
        "各模型评估明细",
        ["模型", "类型", "预测类别", "真实类别", "置信度", "IoU", "预测 bbox", "GT bbox"],
        evaluation_rows,
    )
    _add_table_sheet(
        workbook,
        "Params",
        "模型对比参数",
        ["参数", "数值"],
        _params_rows(payload),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_path)
    return output_path


def _static_file_from_url(base_dir: Path, url: str | None) -> Path | None:
    if not url:
        return None
    path = urlsplit(url).path
    prefix = "/static/"
    if not path.startswith(prefix):
        return None
    candidate = (base_dir / "static" / path[len(prefix):]).resolve()
    static_dir = (base_dir / "static").resolve()
    try:
        candidate.relative_to(static_dir)
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


def create_batch_zip(
    payload: dict[str, Any],
    base_dir: Path,
    output_path: Path,
) -> Path:
    """打包批量结果图、评估图、JSON 摘要和 Excel 报告。"""
    report_path = output_path.with_name(f"{payload['batch_id']}_batch_report.xlsx")
    create_batch_report(payload, report_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for item in payload.get("items") or []:
            if not item.get("success"):
                continue
            image_name = Path(item.get("image_name") or item.get("item_id") or "image").stem
            result_file = _static_file_from_url(base_dir, item.get("image", {}).get("result_url"))
            eval_file = _static_file_from_url(base_dir, item.get("image", {}).get("eval_url"))
            if result_file:
                archive.write(result_file, f"result_images/{image_name}{result_file.suffix}")
            if eval_file:
                archive.write(eval_file, f"eval_images/{image_name}{eval_file.suffix}")
        archive.writestr(
            "summary.json",
            json.dumps(
                {
                    "batch_id": payload.get("batch_id"),
                    "model": payload.get("model"),
                    "params": payload.get("params"),
                    "summary": payload.get("summary"),
                    "items": payload.get("items"),
                },
                ensure_ascii=False,
                indent=2,
            ),
        )
        archive.write(report_path, "report.xlsx")
    return output_path
