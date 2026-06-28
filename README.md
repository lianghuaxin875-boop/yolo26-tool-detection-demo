# YOLO26 Tool Detection & Evaluation Dashboard

基于 YOLO26 的工业工具识别与多模型评估可视化平台。项目从单张图片检测 Demo 升级为可扩展的模型部署、批量测试、错误分析和自动化报告系统，支持单图检测、批量检测、参数调节、TP / FP / FN 与错分类分析、Excel 报告导出以及多模型对比。

![YOLO26 Dashboard](static/assets/images/design-reference-hero.png)

## V3.0 功能

- [x] 单图工具目标检测
- [x] 多图片批量检测
- [x] YOLO `.txt` 真实标注评估
- [x] TP / FP / FN 分析
- [x] 相同位置、不同类别的错分类分析
- [x] `conf`、`iou`、`imgsz`、`match_iou` 参数调节
- [x] `models/` 多模型注册、可用性检查、缓存与切换
- [x] 1–4 个可用模型的兼容对比；推荐使用 2–4 个
- [x] 单图、批量、多模型 Excel 报告
- [x] 批量结果图片、JSON 与 Excel 的 ZIP 下载
- [x] 数据增强实验结果与可视化占位模块
- [x] 深色科技感响应式前端

## 项目亮点

- 不只是 YOLO 推理页面，而是完整的检测与模型评估平台。
- 将噪声、旋转、遮挡和综合增强实验统一登记到模型注册表。
- 分别统计误检、漏检和错分类，便于定位模型性能变化原因。
- 使用同一组参数横向比较不同模型，保证对比条件一致。
- 自动生成结构化 Excel 与批量 ZIP 报告，方便实验归档和面试展示。
- 模型缺失不会导致页面崩溃，前端会将对应模型显示为不可用。

## 技术栈

- Python
- Flask
- Ultralytics YOLO
- OpenCV
- openpyxl
- NumPy
- Pillow
- HTML
- CSS
- JavaScript

## 项目结构

```text
yolo26-tool-detection-demo/
├── app.py
├── model_registry.json
├── requirements.txt
├── start_demo.bat
├── models/
│   ├── best.pt
│   ├── final_mixed.pt
│   ├── noise.pt
│   ├── rotate.pt
│   ├── occlusion_keep.pt
│   ├── occlusion_delete.pt
│   └── rotate_noise.pt
├── templates/
│   └── index.html
├── static/
│   ├── style.css
│   ├── script.js
│   ├── uploads/
│   ├── results/
│   ├── exports/
│   └── assets/
│       ├── charts/
│       └── examples/
└── utils/
    ├── file_utils.py
    ├── model_utils.py
    ├── report_export.py
    ├── yolo_eval.py
    └── yolo_infer.py
```

`uploads/`、`results/` 和 `exports/` 中的运行时文件不会提交到 GitHub。

## 快速开始

建议使用 Python 3.10–3.12。

```bash
git clone https://github.com/lianghuaxin875-boop/yolo26-tool-detection-demo.git
cd yolo26-tool-detection-demo
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

浏览器打开：

```text
http://127.0.0.1:5000
```

Windows 用户也可以双击 `start_demo.bat`。脚本会检查依赖并打开本地页面。

## 模型文件

模型权重统一放在 `models/` 文件夹，模型元数据登记在 `model_registry.json`。

默认模型优先级：

1. `models/final_mixed.pt`
2. `models/best.pt`
3. 注册表中的第一个可用模型

可以只保留 `best.pt`。其他权重不存在时，页面会显示“模型文件未找到”，不会影响已有模型运行。

新增模型时，在 `model_registry.json` 中增加：

```json
{
  "id": "custom_model",
  "name": "custom model",
  "path": "models/custom_model.pt",
  "description": "模型说明",
  "precision": null,
  "recall": null,
  "map50": null,
  "map5095": null,
  "tag": "自定义"
}
```

## YOLO 标注格式

可选上传 UTF-8 编码的 YOLO 检测标注：

```text
class_id x_center y_center width height
```

坐标必须是 `0–1` 的归一化值，`class_id` 必须与对应模型的类别顺序一致。批量检测时按照基础文件名匹配：

```text
image001.jpg  <->  image001.txt
tool_01.png   <->  tool_01.txt
```

## 评估规则

系统按照 IoU 从高到低进行一对一匹配：

- 同类别且 IoU ≥ `match_iou`：TP。
- 不同类别但 IoU ≥ `match_iou`：错分类。
- 没有匹配 GT 的预测框：FP。
- 没有匹配预测框的 GT：FN。

指标计算：

```text
Precision = TP / (TP + FP + Misclassification)
Recall    = TP / (TP + FN + Misclassification)
F1        = 2 × Precision × Recall / (Precision + Recall)
```

评估图颜色：

- 绿色：TP
- 红色：FP
- 橙色：FN
- 紫色：错分类

单张图片统计适合分析具体案例，不等同于完整数据集 mAP。

## API

| 方法 | 路径 | 功能 |
| --- | --- | --- |
| GET | `/` | Dashboard 首页 |
| GET | `/api/models` | 模型列表、训练指标与可用状态 |
| POST | `/api/predict` | 单图检测与可选 GT 评估 |
| POST | `/predict` | V2.0 单图兼容接口 |
| POST | `/api/batch_predict` | 批量检测与汇总评估 |
| POST | `/api/compare_models` | 相同图片的多模型对比 |
| GET | `/api/export/single/<result_id>` | 单图 Excel |
| GET | `/api/export/batch/<batch_id>` | 批量 Excel |
| GET | `/api/export/compare/<compare_id>` | 多模型 Excel |
| GET | `/api/download/results/<batch_id>` | 批量结果 ZIP |

推理参数默认值：

```text
conf=0.25
iou=0.60
imgsz=640
match_iou=0.50
```

上传图片单文件限制为 20 MB，支持 JPG、JPEG、PNG、BMP、WEBP。

## Excel 报告

单图报告：

- `Summary`
- `Detections`
- `TP_Details`
- `FP_Details`
- `FN_Details`
- `Misclassifications`
- `Params`

批量报告：

- `Batch_Summary`
- `Image_Details`
- `All_Detections`
- `All_FP`
- `All_FN`
- `All_Misclassifications`
- `Params`

多模型对比报告：

- `Compare_Summary`
- `Model_Details`
- `Detections_By_Model`
- `Evaluation_By_Model`
- `Params`

报告包含统一标题、表头样式、自动列宽、冻结窗格、三位小数和关键指标柱状图。

## 后续计划

- [ ] 接入真实训练曲线、PR/F1 曲线和混淆矩阵
- [ ] 支持视频与摄像头检测
- [ ] 支持 ONNX、TensorRT 等更多模型格式
- [ ] 增加数据库与检测历史记录
- [ ] 支持数据集级 mAP 计算
- [ ] Docker 与在线部署
- [ ] FastAPI 异步任务队列

## License

本项目采用 [GNU AGPL v3](LICENSE) 开源协议。
