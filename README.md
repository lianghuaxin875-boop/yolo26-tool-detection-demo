# YOLO26 Tool Detection Demo

一个面向工业工具识别场景的 YOLO26 多类别目标检测 Web Demo。项目使用 Flask 提供推理接口，前端使用原生 HTML、CSS 和 JavaScript，实现图片上传、检测结果可视化以及基于 YOLO 标注的漏检/误检分析。

![项目首页](static/assets/images/design-reference-hero.png)

## 当前功能

- [x] 深色科技感响应式作品集页面
- [x] 上传图片并调用 `best.pt` 完成真实推理
- [x] 返回类别名称、置信度和 bbox 坐标
- [x] 保存并展示带检测框的结果图片
- [x] 展示目标数、类别数、置信度分布和推理耗时
- [x] 可选上传 YOLO `.txt` 标注文件
- [x] 按同类别且 IoU ≥ 0.5 计算 TP、FP、FN
- [x] 展示 Precision、Recall、F1 和平均匹配 IoU
- [x] 在结果图中标记 TP、FP 和 FN

## 项目结构

```text
yolo26-tool-detection-demo/
├── app.py
├── best.pt
├── requirements.txt
├── start_demo.bat
├── templates/
│   └── index.html
└── static/
    ├── style.css
    ├── script.js
    ├── assets/
    ├── uploads/
    └── results/
```

`static/uploads/` 和 `static/results/` 中的运行时文件不会提交到 GitHub。

## 快速开始

建议使用 Python 3.10–3.12。

```bash
git clone https://github.com/lianghuaxin875-boop/yolo26-tool-detection-demo.git
cd yolo26-tool-detection-demo
python -m venv .venv
```

Windows：

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

然后访问 [http://127.0.0.1:5000](http://127.0.0.1:5000)。

Windows 用户也可以双击 `start_demo.bat` 启动。

## 推理接口

### `POST /predict`

表单字段：

- `image`：必填，支持 jpg、jpeg、png、bmp、webp，最大 20 MB。
- `label`：可选，YOLO 格式的 UTF-8 `.txt` 标注文件。

推理参数：

```text
conf=0.25
iou=0.6
imgsz=640
```

标注文件每行格式：

```text
class_id x_center y_center width height
```

坐标均为相对于图片尺寸的归一化数值，`class_id` 必须与 `best.pt` 中的类别顺序一致。

## 评估逻辑

上传标注文件后，系统使用同类别、IoU ≥ 0.5 的一对一贪心匹配：

- TP：预测类别正确且与真实框匹配。
- FP：没有匹配真实框的预测目标。
- FN：没有匹配预测框的真实目标。

结果图颜色：

- 绿色：TP
- 红色：FP
- 橙色：FN

单张图片的 TP/FP/FN 适合定位具体案例，不等同于完整数据集上的 mAP。正式模型对比仍建议使用固定测试集批量评估。

## 后续路线

- [ ] 批量图片检测与 ZIP 导出
- [ ] 数据集级 Precision、Recall、F1 和 mAP 汇总
- [ ] PR 曲线、混淆矩阵和训练曲线接入真实数据
- [ ] 可配置置信度、IoU 和输入尺寸
- [ ] 模型版本切换与对比
- [ ] 检测历史记录
- [ ] Docker 部署
- [ ] FastAPI 版本与异步任务队列

## 模型说明

仓库中的 `best.pt` 用于当前 Demo 推理。模型适用于本项目定义的 20 类工具类别；在其他数据分布上的效果需要重新验证。

## License

本项目采用 [GNU AGPL v3](LICENSE) 开源协议。
