(() => {
  "use strict";

  const state = {
    models: [],
    defaultModelId: "",
    file: null,
    labelFile: null,
    imageUrl: "",
    detecting: false,
    batchImages: [],
    batchLabels: [],
    batchRunning: false,
    compareFile: null,
    compareLabel: null,
    comparing: false,
    lastSingleResultId: "",
    lastBatchId: "",
    lastCompareId: ""
  };

  const allowedImageExtensions = new Set(["jpg", "jpeg", "png", "bmp", "webp"]);
  const maxFileSize = 20 * 1024 * 1024;
  const maxLabelSize = 1024 * 1024;

  const $ = (selector) => document.querySelector(selector);
  const $$ = (selector) => [...document.querySelectorAll(selector)];
  const elements = {
    body: document.body,
    header: $(".site-header"),
    menuToggle: $(".menu-toggle"),
    navLinks: $$(".nav-links a"),
    modelSelect: $("#modelSelect"),
    modelAvailability: $("#modelAvailability"),
    modelDescription: $("#modelDescription"),
    selectedModelTag: $("#selectedModelTag"),
    selectedPrecision: $("#selectedPrecision"),
    selectedRecall: $("#selectedRecall"),
    selectedMap50: $("#selectedMap50"),
    selectedMap5095: $("#selectedMap5095"),
    parameterReset: $("#parameterReset"),
    confInput: $("#confInput"),
    iouInput: $("#iouInput"),
    imgszInput: $("#imgszInput"),
    matchIouInput: $("#matchIouInput"),
    imageInput: $("#imageInput"),
    labelInput: $("#labelInput"),
    labelSelectButton: $("#labelSelectButton"),
    labelClearButton: $("#labelClearButton"),
    labelMeta: $("#labelMeta"),
    dropZone: $("#dropZone"),
    previewFrame: $(".preview-frame"),
    previewImage: $("#previewImage"),
    fileMeta: $("#fileMeta"),
    detectButton: $("#detectButton"),
    resultStatus: $("#resultStatus"),
    statusText: $("#statusText"),
    resultVisual: $("#resultVisual"),
    resultImage: $("#resultImage"),
    resultTableBody: $("#resultTableBody"),
    analysisPanel: $("#analysisPanel"),
    evaluationMode: $("#evaluationMode"),
    evaluationEmpty: $("#evaluationEmpty"),
    evaluationBlock: $("#evaluationBlock"),
    classDistribution: $("#classDistribution"),
    missedTargetsList: $("#missedTargetsList"),
    statTargetCount: $("#statTargetCount"),
    statAverageConfidence: $("#statAverageConfidence"),
    statClassCount: $("#statClassCount"),
    statInferenceTime: $("#statInferenceTime"),
    statMinConfidence: $("#statMinConfidence"),
    statMaxConfidence: $("#statMaxConfidence"),
    evalTp: $("#evalTp"),
    evalFp: $("#evalFp"),
    evalFn: $("#evalFn"),
    evalMisclass: $("#evalMisclass"),
    evalPrecision: $("#evalPrecision"),
    evalRecall: $("#evalRecall"),
    evalF1: $("#evalF1"),
    evalMeanIou: $("#evalMeanIou"),
    iouThresholdText: $("#iouThresholdText"),
    evaluationDetails: $("#evaluationDetails"),
    tpDetailCount: $("#tpDetailCount"),
    fpDetailCount: $("#fpDetailCount"),
    fnDetailCount: $("#fnDetailCount"),
    misclassDetailCount: $("#misclassDetailCount"),
    tpTableBody: $("#tpTableBody"),
    fpTableBody: $("#fpTableBody"),
    fnTableBody: $("#fnTableBody"),
    misclassTableBody: $("#misclassTableBody"),
    batchImagesInput: $("#batchImagesInput"),
    batchLabelsInput: $("#batchLabelsInput"),
    batchImagesButton: $("#batchImagesButton"),
    batchLabelsButton: $("#batchLabelsButton"),
    batchImagesMeta: $("#batchImagesMeta"),
    batchLabelsMeta: $("#batchLabelsMeta"),
    batchDetectButton: $("#batchDetectButton"),
    batchProgress: $("#batchProgress"),
    batchProgressText: $("#batchProgressText"),
    batchProgressValue: $("#batchProgressValue"),
    batchProgressBar: $("#batchProgressBar"),
    batchStatus: $("#batchStatus"),
    batchStatusText: $("#batchStatusText"),
    batchSummaryGrid: $("#batchSummaryGrid"),
    batchTableBody: $("#batchTableBody"),
    compareImageInput: $("#compareImageInput"),
    compareLabelInput: $("#compareLabelInput"),
    compareImageMeta: $("#compareImageMeta"),
    compareLabelMeta: $("#compareLabelMeta"),
    compareModelOptions: $("#compareModelOptions"),
    compareButton: $("#compareButton"),
    compareStatus: $("#compareStatus"),
    compareStatusText: $("#compareStatusText"),
    compareResultGrid: $("#compareResultGrid"),
    compareTableBody: $("#compareTableBody"),
    exportSingleButton: $("#exportSingleButton"),
    exportBatchButton: $("#exportBatchButton"),
    downloadZipButton: $("#downloadZipButton"),
    exportCompareButton: $("#exportCompareButton"),
    exportStatus: $("#exportStatus"),
    exportStatusText: $("#exportStatusText"),
    backToTop: $("#backToTop")
  };

  const formatFileSize = (bytes) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  };

  const getExtension = (filename) => {
    const segments = filename.toLowerCase().split(".");
    return segments.length > 1 ? segments.pop() : "";
  };

  const formatMetric = (value, decimals = 3, fallback = "—") => {
    if (value === null || value === undefined || value === "") return fallback;
    const number = Number(value);
    return Number.isFinite(number) ? number.toFixed(decimals) : fallback;
  };

  const bboxText = (bbox) => (
    Array.isArray(bbox) ? `[${bbox.join(", ")}]` : "—"
  );

  const setPanelStatus = (panel, textElement, stateName, message) => {
    panel.dataset.state = stateName;
    textElement.textContent = message;
  };

  const setStatus = (stateName, message) => {
    setPanelStatus(elements.resultStatus, elements.statusText, stateName, message);
  };

  const setTableMessage = (tbody, colspan, message) => {
    tbody.textContent = "";
    const row = document.createElement("tr");
    row.className = "table-empty-row";
    const cell = document.createElement("td");
    cell.colSpan = colspan;
    cell.textContent = message;
    row.appendChild(cell);
    tbody.appendChild(row);
  };

  const appendTextCells = (row, values) => {
    values.forEach((value) => {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.appendChild(cell);
    });
  };

  const parseResponse = async (response) => {
    try {
      return await response.json();
    } catch {
      throw new Error(`后端返回了无法解析的数据（HTTP ${response.status}）`);
    }
  };

  const fetchJson = async (url, options = {}) => {
    const response = await fetch(url, options);
    const data = await parseResponse(response);
    if (!response.ok || !data.success) {
      throw new Error(data.message || `请求失败（HTTP ${response.status}）`);
    }
    return data;
  };

  const cacheBust = (url) => {
    const separator = url.includes("?") ? "&" : "?";
    return `${url}${separator}t=${Date.now()}`;
  };

  const validateImage = (file) => {
    if (!file) throw new Error("请选择图片");
    if (!allowedImageExtensions.has(getExtension(file.name))) {
      throw new Error("仅支持 JPG、JPEG、PNG、BMP、WEBP 格式的图片");
    }
    if (file.size > maxFileSize) throw new Error("单张图片不能超过 20 MB");
    return file;
  };

  const validateLabel = (file) => {
    if (!file) return null;
    if (getExtension(file.name) !== "txt") {
      throw new Error("真实标注文件必须是 YOLO 检测格式的 .txt 文件");
    }
    if (file.size > maxLabelSize) throw new Error("标注文件不能超过 1 MB");
    return file;
  };

  const getParams = () => ({
    conf: elements.confInput.value,
    iou: elements.iouInput.value,
    imgsz: elements.imgszInput.value,
    match_iou: elements.matchIouInput.value
  });

  const appendCommonFormData = (formData) => {
    const params = getParams();
    Object.entries(params).forEach(([key, value]) => formData.append(key, value));
  };

  const currentModel = () => (
    state.models.find((model) => model.id === elements.modelSelect.value) || null
  );

  const renderModelCard = () => {
    const model = currentModel();
    if (!model) {
      elements.modelAvailability.dataset.state = "missing";
      elements.modelAvailability.textContent = "模型未找到";
      elements.modelDescription.textContent = "models/ 文件夹中没有可用权重。";
      [elements.selectedPrecision, elements.selectedRecall, elements.selectedMap50, elements.selectedMap5095]
        .forEach((element) => { element.textContent = "—"; });
      elements.selectedModelTag.textContent = "UNAVAILABLE";
      elements.detectButton.disabled = true;
      updateCompareButton();
      return;
    }

    elements.modelAvailability.dataset.state = model.available ? "available" : "missing";
    elements.modelAvailability.textContent = model.available ? "可用" : "模型文件未找到";
    elements.modelDescription.textContent = model.description || "暂无模型说明";
    elements.selectedModelTag.textContent = model.tag || "MODEL";
    elements.selectedPrecision.textContent = formatMetric(model.metrics?.precision);
    elements.selectedRecall.textContent = formatMetric(model.metrics?.recall);
    elements.selectedMap50.textContent = formatMetric(model.metrics?.map50);
    elements.selectedMap5095.textContent = formatMetric(model.metrics?.map5095);
    elements.detectButton.disabled = !state.file || !model.available || state.detecting;
    updateBatchButton();
  };

  const renderCompareModelOptions = () => {
    elements.compareModelOptions.textContent = "";
    if (!state.models.length) {
      const empty = document.createElement("p");
      empty.textContent = "模型注册表中暂无模型";
      elements.compareModelOptions.appendChild(empty);
      return;
    }
    const availableModels = state.models.filter((model) => model.available);
    state.models.forEach((model) => {
      const label = document.createElement("label");
      label.className = `model-option${model.available ? "" : " unavailable"}`;
      const input = document.createElement("input");
      input.type = "checkbox";
      input.name = "compareModels";
      input.value = model.id;
      input.disabled = !model.available;
      input.checked = model.available && (
        model.id === state.defaultModelId ||
        (availableModels.length > 1 && availableModels.indexOf(model) < 2)
      );
      const copy = document.createElement("span");
      const name = document.createElement("strong");
      name.textContent = model.name;
      const tag = document.createElement("small");
      tag.textContent = model.available ? model.tag : "模型文件未找到";
      copy.append(name, tag);
      label.append(input, copy);
      elements.compareModelOptions.appendChild(label);
      input.addEventListener("change", () => {
        const checked = $$('input[name="compareModels"]:checked');
        if (checked.length > 4) {
          input.checked = false;
          setPanelStatus(
            elements.compareStatus,
            elements.compareStatusText,
            "error",
            "一次最多选择 4 个模型"
          );
        }
        updateCompareButton();
      });
    });
    updateCompareButton();
  };

  const loadModels = async () => {
    elements.modelSelect.disabled = true;
    try {
      const data = await fetchJson(elements.body.dataset.modelsUrl || "/api/models");
      state.models = data.models || [];
      state.defaultModelId = data.default_model_id || "";
      elements.modelSelect.textContent = "";
      state.models.forEach((model) => {
        const option = document.createElement("option");
        option.value = model.id;
        option.disabled = !model.available;
        option.textContent = `${model.name} · ${model.available ? model.tag : "模型文件未找到"}`;
        elements.modelSelect.appendChild(option);
      });
      const defaultModel = state.models.find(
        (model) => model.id === state.defaultModelId && model.available
      );
      if (defaultModel) elements.modelSelect.value = defaultModel.id;
      elements.modelSelect.disabled = !defaultModel;
      renderModelCard();
      renderCompareModelOptions();
    } catch (error) {
      elements.modelSelect.innerHTML = '<option value="">模型列表读取失败</option>';
      elements.modelAvailability.dataset.state = "missing";
      elements.modelAvailability.textContent = "连接失败";
      elements.modelDescription.textContent = error.message;
      elements.detectButton.disabled = true;
      renderCompareModelOptions();
    }
  };

  const resetSingleResult = () => {
    elements.resultVisual.classList.remove("has-result");
    elements.resultImage.removeAttribute("src");
    elements.analysisPanel.hidden = true;
    elements.evaluationDetails.hidden = true;
    setTableMessage(elements.resultTableBody, 6, "暂无检测数据");
    state.lastSingleResultId = "";
    elements.exportSingleButton.disabled = true;
    setStatus("idle", "图片已就绪，点击“开始检测”调用 YOLO26 模型");
  };

  const showSingleError = (message, updateTable = false) => {
    setStatus("error", message);
    if (updateTable) setTableMessage(elements.resultTableBody, 6, "检测失败，请检查后端与模型配置");
  };

  const loadFile = (file) => {
    try {
      validateImage(file);
      if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
      state.file = file;
      state.imageUrl = URL.createObjectURL(file);
      elements.previewImage.src = state.imageUrl;
      elements.previewFrame.classList.add("has-image");
      elements.fileMeta.textContent = `${file.name} · ${formatFileSize(file.size)}`;
      resetSingleResult();
      renderModelCard();
    } catch (error) {
      showSingleError(error.message);
    }
  };

  const loadLabelFile = (file) => {
    try {
      validateLabel(file);
      state.labelFile = file;
      elements.labelMeta.textContent = `${file.name} · ${formatFileSize(file.size)}`;
      elements.labelClearButton.hidden = false;
      if (state.file) {
        resetSingleResult();
        setStatus("idle", "图片和真实标注已就绪，可开始检测与完整评估");
      }
    } catch (error) {
      showSingleError(error.message);
    }
  };

  const clearLabelFile = () => {
    state.labelFile = null;
    elements.labelInput.value = "";
    elements.labelMeta.textContent = "未选择标注文件";
    elements.labelClearButton.hidden = true;
    if (state.file) resetSingleResult();
  };

  const renderDetections = (detections) => {
    if (!Array.isArray(detections) || detections.length === 0) {
      setTableMessage(elements.resultTableBody, 6, "未检测到目标");
      return;
    }
    elements.resultTableBody.textContent = "";
    detections.forEach((detection, index) => {
      const row = document.createElement("tr");
      appendTextCells(row, [
        detection.id ?? index + 1,
        detection.class_name || "unknown",
        formatMetric(detection.confidence),
        bboxText(detection.bbox_xyxy || detection.bbox),
        detection.model_name || currentModel()?.name || "—"
      ]);
      const statusCell = document.createElement("td");
      const badge = document.createElement("span");
      const status = detection.evaluation_status || "UNASSESSED";
      const labels = {
        TP: "TP 正确",
        FP: "FP 误检",
        MISCLASSIFICATION: "错分类",
        UNASSESSED: "需要标注"
      };
      badge.className = `detection-status ${status.toLowerCase()}`;
      badge.textContent = labels[status] || status;
      if (detection.matched_iou != null) {
        badge.title = `匹配 IoU：${formatMetric(detection.matched_iou)}`;
      }
      statusCell.appendChild(badge);
      row.appendChild(statusCell);
      elements.resultTableBody.appendChild(row);
    });
  };

  const renderDetailTable = (tbody, items, columns, colspan, emptyMessage) => {
    if (!items?.length) {
      setTableMessage(tbody, colspan, emptyMessage);
      return;
    }
    tbody.textContent = "";
    items.forEach((item, index) => {
      const row = document.createElement("tr");
      const values = columns.map((column) => {
        if (column === "id") return item.id ?? index + 1;
        if (column.includes("bbox")) return bboxText(item[column]);
        if (column === "confidence" || column === "iou") return formatMetric(item[column]);
        return item[column] ?? "—";
      });
      appendTextCells(row, values);
      tbody.appendChild(row);
    });
  };

  const renderEvaluationDetails = (evaluation) => {
    if (!evaluation) {
      elements.evaluationDetails.hidden = true;
      return;
    }
    elements.evaluationDetails.hidden = false;
    const tp = evaluation.tp_list || [];
    const fp = evaluation.fp_list || [];
    const fn = evaluation.fn_list || [];
    const misclass = evaluation.misclassification_list || [];
    elements.tpDetailCount.textContent = tp.length;
    elements.fpDetailCount.textContent = fp.length;
    elements.fnDetailCount.textContent = fn.length;
    elements.misclassDetailCount.textContent = misclass.length;
    renderDetailTable(elements.tpTableBody, tp, [
      "id", "predicted_class", "true_class", "confidence", "iou", "prediction_bbox", "gt_bbox"
    ], 7, "没有 TP 正确检测");
    renderDetailTable(elements.fpTableBody, fp, [
      "id", "predicted_class", "confidence", "prediction_bbox", "error_type"
    ], 5, "没有 FP 误检");
    renderDetailTable(elements.fnTableBody, fn, [
      "id", "true_class", "gt_bbox", "error_type"
    ], 4, "没有 FN 漏检");
    renderDetailTable(elements.misclassTableBody, misclass, [
      "id", "predicted_class", "true_class", "confidence", "iou", "prediction_bbox", "gt_bbox", "error_type"
    ], 8, "没有错分类");
  };

  const renderAnalytics = (summary = {}, evaluation = null) => {
    elements.analysisPanel.hidden = false;
    elements.statTargetCount.textContent = summary.num_predictions ?? 0;
    elements.statAverageConfidence.textContent = formatMetric(summary.avg_confidence ?? 0);
    elements.statClassCount.textContent = summary.num_classes ?? 0;
    elements.statInferenceTime.textContent = formatMetric(summary.inference_time_ms ?? 0, 1);
    elements.statMinConfidence.textContent = formatMetric(summary.min_confidence ?? 0);
    elements.statMaxConfidence.textContent = formatMetric(summary.max_confidence ?? 0);

    elements.classDistribution.textContent = "";
    const distribution = summary.class_distribution || [];
    if (!distribution.length) {
      const empty = document.createElement("p");
      empty.textContent = "暂无类别数据";
      elements.classDistribution.appendChild(empty);
    } else {
      distribution.forEach((item) => {
        const chip = document.createElement("span");
        chip.className = "class-chip";
        const name = document.createElement("span");
        name.textContent = item.class_name;
        const count = document.createElement("b");
        count.textContent = item.count;
        chip.append(name, count);
        elements.classDistribution.appendChild(chip);
      });
    }

    if (!evaluation) {
      elements.evaluationMode.textContent = "需要标注文件";
      elements.evaluationEmpty.hidden = false;
      elements.evaluationBlock.hidden = true;
      renderEvaluationDetails(null);
      return;
    }

    elements.evaluationMode.textContent = "真实标注评估";
    elements.evaluationEmpty.hidden = true;
    elements.evaluationBlock.hidden = false;
    elements.evalTp.textContent = evaluation.tp ?? 0;
    elements.evalFp.textContent = evaluation.fp ?? 0;
    elements.evalFn.textContent = evaluation.fn ?? 0;
    elements.evalMisclass.textContent = evaluation.misclassifications ?? 0;
    elements.evalPrecision.textContent = formatMetric(evaluation.precision ?? 0);
    elements.evalRecall.textContent = formatMetric(evaluation.recall ?? 0);
    elements.evalF1.textContent = formatMetric(evaluation.f1 ?? evaluation.f1_score ?? 0);
    elements.evalMeanIou.textContent = formatMetric(
      evaluation.avg_match_iou ?? evaluation.mean_matched_iou ?? 0
    );
    elements.iouThresholdText.textContent =
      `匹配阈值：IoU ≥ ${formatMetric(evaluation.match_iou ?? 0.5, 2)}`;

    elements.missedTargetsList.textContent = "";
    const missed = evaluation.fn_list || evaluation.missed_targets || [];
    if (!missed.length) {
      const empty = document.createElement("p");
      empty.textContent = "没有漏检目标";
      elements.missedTargetsList.appendChild(empty);
    } else {
      missed.forEach((target) => {
        const row = document.createElement("div");
        row.className = "missed-target-row";
        const name = document.createElement("span");
        name.textContent = `FN · ${target.true_class || target.class_name}`;
        const bbox = document.createElement("code");
        bbox.textContent = bboxText(target.gt_bbox || target.bbox);
        row.append(name, bbox);
        elements.missedTargetsList.appendChild(row);
      });
    }
    renderEvaluationDetails(evaluation);
  };

  const runDetection = async () => {
    if (!state.file || state.detecting || !currentModel()?.available) return;
    state.detecting = true;
    elements.detectButton.classList.add("loading");
    elements.detectButton.disabled = true;
    elements.resultVisual.classList.remove("has-result");
    elements.analysisPanel.hidden = true;
    elements.evaluationDetails.hidden = true;
    setTableMessage(elements.resultTableBody, 6, "模型推理中...");
    setStatus("loading", `检测中... 正在调用 ${currentModel().name}`);

    const formData = new FormData();
    formData.append("image", state.file);
    if (state.labelFile) formData.append("label", state.labelFile);
    formData.append("model_id", currentModel().id);
    appendCommonFormData(formData);

    try {
      const data = await fetchJson(elements.body.dataset.predictUrl || "/api/predict", {
        method: "POST",
        body: formData
      });
      const resultUrl = data.image?.eval_url || data.image?.result_url || data.result_image;
      if (!resultUrl) throw new Error("后端未返回检测结果图片");
      elements.resultImage.src = cacheBust(resultUrl);
      elements.resultVisual.classList.add("has-result");
      renderDetections(data.detections);
      renderAnalytics(data.summary || {}, data.evaluation);
      state.lastSingleResultId = data.result_id || "";
      elements.exportSingleButton.disabled = !state.lastSingleResultId;
      const evaluationMessage = data.evaluation
        ? `${data.message}；TP ${data.summary.tp} / FP ${data.summary.fp} / FN ${data.summary.fn} / 错分类 ${data.summary.misclassifications}`
        : data.message;
      setStatus("success", evaluationMessage);
    } catch (error) {
      elements.resultVisual.classList.remove("has-result");
      elements.resultImage.removeAttribute("src");
      const message = error instanceof TypeError
        ? "无法连接后端，请确认 Flask 服务已启动"
        : error.message || "检测失败，请稍后重试";
      showSingleError(message, true);
    } finally {
      state.detecting = false;
      elements.detectButton.classList.remove("loading");
      renderModelCard();
    }
  };

  const updateBatchButton = () => {
    elements.batchDetectButton.disabled = (
      !state.batchImages.length ||
      !currentModel()?.available ||
      state.batchRunning
    );
  };

  const loadBatchImages = (files) => {
    try {
      state.batchImages = [...files].map(validateImage);
      elements.batchImagesMeta.textContent =
        `已选择 ${state.batchImages.length} 张图片 · ${formatFileSize(state.batchImages.reduce((sum, file) => sum + file.size, 0))}`;
      setPanelStatus(elements.batchStatus, elements.batchStatusText, "idle", "批量图片已就绪");
    } catch (error) {
      state.batchImages = [];
      setPanelStatus(elements.batchStatus, elements.batchStatusText, "error", error.message);
    }
    updateBatchButton();
  };

  const loadBatchLabels = (files) => {
    try {
      state.batchLabels = [...files].map(validateLabel);
      const uniqueNames = new Set(state.batchLabels.map((file) => file.name.replace(/\.[^.]+$/, "").toLowerCase()));
      if (uniqueNames.size !== state.batchLabels.length) throw new Error("标注文件基础名不能重复");
      elements.batchLabelsMeta.textContent = `已选择 ${state.batchLabels.length} 个标注文件`;
    } catch (error) {
      state.batchLabels = [];
      setPanelStatus(elements.batchStatus, elements.batchStatusText, "error", error.message);
    }
  };

  const setBatchProgress = (value, message) => {
    const rounded = Math.max(0, Math.min(100, Math.round(value)));
    elements.batchProgressValue.textContent = `${rounded}%`;
    elements.batchProgressBar.style.width = `${rounded}%`;
    elements.batchProgressText.textContent = message;
  };

  const renderBatchSummary = (summary) => {
    $$("[data-key]", elements.batchSummaryGrid).forEach((element) => {
      const key = element.dataset.key;
      const value = summary[key];
      const isRate = ["precision", "recall", "f1", "avg_match_iou"].includes(key);
      const isTime = key === "avg_inference_time_ms";
      element.textContent = isRate
        ? formatMetric(value)
        : isTime
          ? `${formatMetric(value, 1)} ms`
          : (value ?? "—");
    });
  };

  const renderBatchTable = (items) => {
    if (!items?.length) {
      setTableMessage(elements.batchTableBody, 14, "暂无批量检测数据");
      return;
    }
    elements.batchTableBody.textContent = "";
    items.forEach((item) => {
      const row = document.createElement("tr");
      if (!item.success) {
        const name = document.createElement("td");
        name.textContent = item.image_name || "未知图片";
        const error = document.createElement("td");
        error.colSpan = 13;
        error.className = "table-error";
        error.textContent = item.message || "处理失败";
        row.append(name, error);
      } else {
        const summary = item.summary;
        appendTextCells(row, [
          item.image_name,
          item.model?.name || "—",
          summary.num_predictions,
          summary.gt_count ?? "未标注",
          summary.tp ?? "—",
          summary.fp ?? "—",
          summary.fn ?? "—",
          summary.misclassifications ?? "—",
          formatMetric(summary.precision),
          formatMetric(summary.recall),
          formatMetric(summary.f1),
          formatMetric(summary.avg_match_iou),
          `${formatMetric(summary.inference_time_ms, 1)} ms`
        ]);
        const linkCell = document.createElement("td");
        const link = document.createElement("a");
        link.className = "table-link";
        link.href = item.image?.eval_url || item.image?.result_url || "#";
        link.target = "_blank";
        link.rel = "noopener";
        link.textContent = "查看";
        linkCell.appendChild(link);
        row.appendChild(linkCell);
      }
      elements.batchTableBody.appendChild(row);
    });
  };

  const runBatchDetection = async () => {
    if (!state.batchImages.length || state.batchRunning || !currentModel()?.available) return;
    state.batchRunning = true;
    updateBatchButton();
    elements.batchDetectButton.classList.add("loading");
    elements.batchProgress.hidden = false;
    setBatchProgress(4, "正在上传并建立批量任务...");
    setPanelStatus(elements.batchStatus, elements.batchStatusText, "loading", "批量检测中...");

    let simulatedProgress = 4;
    const progressTimer = window.setInterval(() => {
      simulatedProgress = Math.min(92, simulatedProgress + Math.max(1, (92 - simulatedProgress) * 0.08));
      setBatchProgress(simulatedProgress, `模型正在处理 ${state.batchImages.length} 张图片...`);
    }, 260);

    const formData = new FormData();
    state.batchImages.forEach((file) => formData.append("images", file));
    state.batchLabels.forEach((file) => formData.append("labels", file));
    formData.append("model_id", currentModel().id);
    appendCommonFormData(formData);

    try {
      const data = await fetchJson(elements.body.dataset.batchUrl || "/api/batch_predict", {
        method: "POST",
        body: formData
      });
      window.clearInterval(progressTimer);
      setBatchProgress(100, "批量检测完成");
      renderBatchSummary(data.summary);
      renderBatchTable(data.items);
      state.lastBatchId = data.batch_id || "";
      elements.exportBatchButton.disabled = !state.lastBatchId;
      elements.downloadZipButton.disabled = !state.lastBatchId;
      setPanelStatus(elements.batchStatus, elements.batchStatusText, "success", data.message);
    } catch (error) {
      window.clearInterval(progressTimer);
      setBatchProgress(0, "任务失败");
      setPanelStatus(
        elements.batchStatus,
        elements.batchStatusText,
        "error",
        error instanceof TypeError ? "无法连接后端，请确认 Flask 服务已启动" : error.message
      );
    } finally {
      state.batchRunning = false;
      elements.batchDetectButton.classList.remove("loading");
      updateBatchButton();
    }
  };

  const selectedCompareModelIds = () => (
    $$('input[name="compareModels"]:checked').map((input) => input.value)
  );

  function updateCompareButton() {
    const selectedCount = selectedCompareModelIds().length;
    elements.compareButton.disabled = (
      !state.compareFile || !selectedCount || state.comparing
    );
    if (selectedCount === 1 && state.compareFile) {
      setPanelStatus(
        elements.compareStatus,
        elements.compareStatusText,
        "idle",
        "当前仅有 1 个可用模型，将以单模型兼容模式运行"
      );
    }
  }

  const renderCompareResults = (results) => {
    elements.compareResultGrid.textContent = "";
    if (!results?.length) {
      const empty = document.createElement("div");
      empty.className = "compare-empty";
      empty.textContent = "暂无模型对比数据";
      elements.compareResultGrid.appendChild(empty);
      setTableMessage(elements.compareTableBody, 12, "暂无模型对比数据");
      return;
    }

    results.forEach((result) => {
      const summary = result.summary;
      const card = document.createElement("article");
      card.className = "compare-result-card";
      const heading = document.createElement("div");
      heading.className = "compare-card-heading";
      const copy = document.createElement("div");
      const tag = document.createElement("span");
      tag.textContent = result.model.tag || "MODEL";
      const title = document.createElement("h3");
      title.textContent = result.model.name;
      copy.append(tag, title);
      const status = document.createElement("small");
      status.textContent = result.model.available ? "AVAILABLE" : "MISSING";
      heading.append(copy, status);
      const image = document.createElement("img");
      image.src = cacheBust(result.image.eval_url || result.image.result_url);
      image.alt = `${result.model.name} 检测结果`;
      const metrics = document.createElement("div");
      metrics.className = "compare-card-metrics";
      [
        ["目标", summary.num_predictions],
        ["平均置信度", formatMetric(summary.avg_confidence)],
        ["TP", summary.tp ?? "需标注"],
        ["FP", summary.fp ?? "需标注"],
        ["FN", summary.fn ?? "需标注"],
        ["错分类", summary.misclassifications ?? "需标注"],
        ["F1", formatMetric(summary.f1)],
        ["耗时", `${formatMetric(summary.inference_time_ms, 1)} ms`]
      ].forEach(([label, value]) => {
        const metric = document.createElement("div");
        const name = document.createElement("span");
        name.textContent = label;
        const number = document.createElement("strong");
        number.textContent = value;
        metric.append(name, number);
        metrics.appendChild(metric);
      });
      const comment = document.createElement("p");
      comment.className = "compare-comment";
      comment.textContent = result.overall_evaluation;
      card.append(heading, image, metrics, comment);
      elements.compareResultGrid.appendChild(card);
    });

    elements.compareTableBody.textContent = "";
    results.forEach((result) => {
      const summary = result.summary;
      const row = document.createElement("tr");
      appendTextCells(row, [
        result.model.name,
        formatMetric(summary.precision),
        formatMetric(summary.recall),
        formatMetric(summary.f1),
        summary.tp ?? "—",
        summary.fp ?? "—",
        summary.fn ?? "—",
        summary.misclassifications ?? "—",
        formatMetric(summary.avg_match_iou),
        summary.num_predictions,
        `${formatMetric(summary.inference_time_ms, 1)} ms`,
        result.overall_evaluation
      ]);
      elements.compareTableBody.appendChild(row);
    });
  };

  const runModelComparison = async () => {
    const modelIds = selectedCompareModelIds();
    if (!state.compareFile || !modelIds.length || state.comparing) return;
    state.comparing = true;
    updateCompareButton();
    elements.compareButton.classList.add("loading");
    elements.compareButton.textContent = "模型对比中...";
    setPanelStatus(elements.compareStatus, elements.compareStatusText, "loading", "正在依次运行所选模型...");

    const formData = new FormData();
    formData.append("image", state.compareFile);
    if (state.compareLabel) formData.append("label", state.compareLabel);
    modelIds.forEach((id) => formData.append("model_ids", id));
    appendCommonFormData(formData);

    try {
      const data = await fetchJson(elements.body.dataset.compareUrl || "/api/compare_models", {
        method: "POST",
        body: formData
      });
      renderCompareResults(data.results);
      state.lastCompareId = data.compare_id || "";
      elements.exportCompareButton.disabled = !state.lastCompareId;
      setPanelStatus(elements.compareStatus, elements.compareStatusText, "success", data.message);
    } catch (error) {
      setPanelStatus(
        elements.compareStatus,
        elements.compareStatusText,
        "error",
        error instanceof TypeError ? "无法连接后端，请确认 Flask 服务已启动" : error.message
      );
    } finally {
      state.comparing = false;
      elements.compareButton.classList.remove("loading");
      elements.compareButton.textContent = "开始模型对比";
      updateCompareButton();
    }
  };

  const startDownload = (path, label) => {
    setPanelStatus(elements.exportStatus, elements.exportStatusText, "loading", `正在生成${label}...`);
    window.location.href = path;
    window.setTimeout(() => {
      setPanelStatus(elements.exportStatus, elements.exportStatusText, "success", `${label}下载请求已提交`);
    }, 600);
  };

  const bindExportButtons = () => {
    elements.exportSingleButton.addEventListener("click", () => {
      if (state.lastSingleResultId) startDownload(`/api/export/single/${state.lastSingleResultId}`, "单图 Excel 报告");
    });
    elements.exportBatchButton.addEventListener("click", () => {
      if (state.lastBatchId) startDownload(`/api/export/batch/${state.lastBatchId}`, "批量 Excel 报告");
    });
    elements.downloadZipButton.addEventListener("click", () => {
      if (state.lastBatchId) startDownload(`/api/download/results/${state.lastBatchId}`, "批量结果 ZIP");
    });
    elements.exportCompareButton.addEventListener("click", () => {
      if (state.lastCompareId) startDownload(`/api/export/compare/${state.lastCompareId}`, "多模型对比 Excel 报告");
    });
  };

  const bindUploads = () => {
    elements.dropZone.addEventListener("click", () => elements.imageInput.click());
    elements.imageInput.addEventListener("change", (event) => loadFile(event.target.files[0]));
    elements.labelSelectButton.addEventListener("click", () => elements.labelInput.click());
    elements.labelInput.addEventListener("change", (event) => loadLabelFile(event.target.files[0]));
    elements.labelClearButton.addEventListener("click", clearLabelFile);
    elements.detectButton.addEventListener("click", runDetection);

    ["dragenter", "dragover", "dragleave", "drop"].forEach((eventName) => {
      document.addEventListener(eventName, (event) => {
        event.preventDefault();
        event.stopPropagation();
      });
    });
    ["dragenter", "dragover"].forEach((eventName) => {
      elements.dropZone.addEventListener(eventName, () => elements.dropZone.classList.add("drag-active"));
    });
    ["dragleave", "drop"].forEach((eventName) => {
      elements.dropZone.addEventListener(eventName, () => elements.dropZone.classList.remove("drag-active"));
    });
    elements.dropZone.addEventListener("drop", (event) => loadFile(event.dataTransfer.files[0]));

    elements.batchImagesButton.addEventListener("click", () => elements.batchImagesInput.click());
    elements.batchLabelsButton.addEventListener("click", () => elements.batchLabelsInput.click());
    elements.batchImagesInput.addEventListener("change", (event) => loadBatchImages(event.target.files));
    elements.batchLabelsInput.addEventListener("change", (event) => loadBatchLabels(event.target.files));
    elements.batchDetectButton.addEventListener("click", runBatchDetection);

    elements.compareImageInput.addEventListener("change", (event) => {
      try {
        state.compareFile = validateImage(event.target.files[0]);
        elements.compareImageMeta.textContent = `${state.compareFile.name} · ${formatFileSize(state.compareFile.size)}`;
        updateCompareButton();
      } catch (error) {
        state.compareFile = null;
        setPanelStatus(elements.compareStatus, elements.compareStatusText, "error", error.message);
      }
    });
    elements.compareLabelInput.addEventListener("change", (event) => {
      try {
        state.compareLabel = validateLabel(event.target.files[0]);
        elements.compareLabelMeta.textContent = state.compareLabel
          ? `${state.compareLabel.name} · ${formatFileSize(state.compareLabel.size)}`
          : "可选 YOLO .txt";
      } catch (error) {
        state.compareLabel = null;
        setPanelStatus(elements.compareStatus, elements.compareStatusText, "error", error.message);
      }
    });
    elements.compareButton.addEventListener("click", runModelComparison);
  };

  const bindParameters = () => {
    elements.modelSelect.addEventListener("change", renderModelCard);
    elements.parameterReset.addEventListener("click", () => {
      elements.confInput.value = "0.25";
      elements.iouInput.value = "0.60";
      elements.imgszInput.value = "640";
      elements.matchIouInput.value = "0.50";
    });
  };

  const bindMobileMenu = () => {
    elements.menuToggle.addEventListener("click", () => {
      const open = elements.body.classList.toggle("menu-open");
      elements.menuToggle.setAttribute("aria-expanded", String(open));
      elements.menuToggle.setAttribute("aria-label", open ? "关闭导航菜单" : "打开导航菜单");
    });
    elements.navLinks.forEach((link) => link.addEventListener("click", () => {
      elements.body.classList.remove("menu-open");
      elements.menuToggle.setAttribute("aria-expanded", "false");
    }));
  };

  const animateMetric = (element) => {
    if (element.dataset.animated === "true") return;
    element.dataset.animated = "true";
    const target = Number(element.dataset.value);
    const decimals = Number(element.dataset.decimals || 0);
    const suffix = element.dataset.suffix || "";
    const start = performance.now();
    const update = (now) => {
      const elapsed = Math.min((now - start) / 1100, 1);
      const value = target * (1 - Math.pow(1 - elapsed, 3));
      element.textContent = `${value.toFixed(decimals)}${suffix}`;
      if (elapsed < 1) requestAnimationFrame(update);
    };
    requestAnimationFrame(update);
  };

  const bindRevealAnimations = () => {
    const revealItems = $$(".reveal");
    if (!("IntersectionObserver" in window)) {
      revealItems.forEach((item) => item.classList.add("in-view"));
      $$(".metric-value").forEach(animateMetric);
      return;
    }
    const observer = new IntersectionObserver((entries, currentObserver) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        entry.target.classList.add("in-view");
        entry.target.querySelectorAll?.(".metric-value").forEach(animateMetric);
        if (entry.target.classList.contains("metric-card")) {
          const metric = entry.target.querySelector(".metric-value");
          if (metric) animateMetric(metric);
        }
        currentObserver.unobserve(entry.target);
      });
    }, { threshold: 0.12, rootMargin: "0px 0px -30px" });
    revealItems.forEach((item) => observer.observe(item));
  };

  const updateActiveNavigation = () => {
    const sections = ["overview", "demo", "batch", "compare", "results", "pipeline", "exports"]
      .map((id) => document.getElementById(id))
      .filter(Boolean);
    const scrollPosition = window.scrollY + 160;
    let activeId = "overview";
    sections.forEach((section) => {
      if (section.offsetTop <= scrollPosition) activeId = section.id;
    });
    elements.navLinks.forEach((link) => {
      link.classList.toggle("active", link.getAttribute("href") === `#${activeId}`);
    });
  };

  const bindScrollUi = () => {
    const handleScroll = () => {
      elements.header.classList.toggle("scrolled", window.scrollY > 20);
      elements.backToTop.classList.toggle("visible", window.scrollY > 700);
      updateActiveNavigation();
    };
    window.addEventListener("scroll", handleScroll, { passive: true });
    handleScroll();
    elements.backToTop.addEventListener("click", () => window.scrollTo({ top: 0, behavior: "smooth" }));
    $$('a[href="#"]').forEach((link) => link.addEventListener("click", (event) => event.preventDefault()));
  };

  const init = async () => {
    bindUploads();
    bindParameters();
    bindExportButtons();
    bindMobileMenu();
    bindRevealAnimations();
    bindScrollUi();
    await loadModels();
  };

  window.addEventListener("DOMContentLoaded", init);
  window.addEventListener("beforeunload", () => {
    if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
  });
})();
