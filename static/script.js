(() => {
  "use strict";

  const state = {
    file: null,
    labelFile: null,
    imageUrl: "",
    detecting: false
  };

  const allowedExtensions = new Set(["jpg", "jpeg", "png", "bmp", "webp"]);
  const maxFileSize = 20 * 1024 * 1024;

  const elements = {
    body: document.body,
    header: document.querySelector(".site-header"),
    menuToggle: document.querySelector(".menu-toggle"),
    navLinks: [...document.querySelectorAll(".nav-links a")],
    imageInput: document.querySelector("#imageInput"),
    labelInput: document.querySelector("#labelInput"),
    labelSelectButton: document.querySelector("#labelSelectButton"),
    labelClearButton: document.querySelector("#labelClearButton"),
    labelMeta: document.querySelector("#labelMeta"),
    dropZone: document.querySelector("#dropZone"),
    previewFrame: document.querySelector(".preview-frame"),
    previewImage: document.querySelector("#previewImage"),
    fileMeta: document.querySelector("#fileMeta"),
    detectButton: document.querySelector("#detectButton"),
    resultStatus: document.querySelector("#resultStatus"),
    statusText: document.querySelector("#statusText"),
    resultVisual: document.querySelector("#resultVisual"),
    resultImage: document.querySelector("#resultImage"),
    resultTableBody: document.querySelector("#resultTableBody"),
    analysisPanel: document.querySelector("#analysisPanel"),
    evaluationMode: document.querySelector("#evaluationMode"),
    evaluationEmpty: document.querySelector("#evaluationEmpty"),
    evaluationBlock: document.querySelector("#evaluationBlock"),
    classDistribution: document.querySelector("#classDistribution"),
    missedTargetsList: document.querySelector("#missedTargetsList"),
    statTargetCount: document.querySelector("#statTargetCount"),
    statAverageConfidence: document.querySelector("#statAverageConfidence"),
    statClassCount: document.querySelector("#statClassCount"),
    statInferenceTime: document.querySelector("#statInferenceTime"),
    statMinConfidence: document.querySelector("#statMinConfidence"),
    statMaxConfidence: document.querySelector("#statMaxConfidence"),
    evalTp: document.querySelector("#evalTp"),
    evalFp: document.querySelector("#evalFp"),
    evalFn: document.querySelector("#evalFn"),
    evalPrecision: document.querySelector("#evalPrecision"),
    evalRecall: document.querySelector("#evalRecall"),
    evalF1: document.querySelector("#evalF1"),
    evalMeanIou: document.querySelector("#evalMeanIou"),
    iouThresholdText: document.querySelector("#iouThresholdText"),
    backToTop: document.querySelector("#backToTop")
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

  const setStatus = (stateName, message) => {
    elements.resultStatus.dataset.state = stateName;
    elements.statusText.textContent = message;
  };

  const renderTableMessage = (message) => {
    elements.resultTableBody.textContent = "";
    const row = document.createElement("tr");
    row.className = "table-empty-row";

    const cell = document.createElement("td");
    cell.colSpan = 5;
    cell.textContent = message;

    row.appendChild(cell);
    elements.resultTableBody.appendChild(row);
  };

  const resetResult = () => {
    elements.resultVisual.classList.remove("has-result");
    elements.resultImage.removeAttribute("src");
    elements.analysisPanel.hidden = true;
    renderTableMessage("暂无检测数据");
    setStatus("idle", "图片已就绪，点击“开始检测”调用 YOLO26 模型");
  };

  const showError = (message, updateTable = false) => {
    setStatus("error", message);
    if (updateTable) {
      renderTableMessage("检测失败，请检查后端服务和模型配置");
    }
  };

  const loadFile = (file) => {
    if (!file) return;

    const extension = getExtension(file.name);
    if (!allowedExtensions.has(extension)) {
      showError("仅支持 JPG、JPEG、PNG、BMP、WEBP 格式的图片");
      return;
    }

    if (file.size > maxFileSize) {
      showError("图片大小不能超过 20 MB");
      return;
    }

    if (state.imageUrl) {
      URL.revokeObjectURL(state.imageUrl);
    }

    state.file = file;
    state.imageUrl = URL.createObjectURL(file);
    elements.previewImage.src = state.imageUrl;
    elements.previewFrame.classList.add("has-image");
    elements.fileMeta.textContent = `${file.name} · ${formatFileSize(file.size)}`;
    elements.detectButton.disabled = false;
    resetResult();
  };

  const loadLabelFile = (file) => {
    if (!file) return;

    if (getExtension(file.name) !== "txt") {
      showError("真实标注文件必须是 YOLO 检测格式的 .txt 文件");
      return;
    }

    if (file.size > 1024 * 1024) {
      showError("标注文件大小不能超过 1 MB");
      return;
    }

    state.labelFile = file;
    elements.labelMeta.textContent = `${file.name} · ${formatFileSize(file.size)}`;
    elements.labelClearButton.hidden = false;

    if (state.file) {
      resetResult();
      setStatus("idle", "图片和真实标注已就绪，可开始检测与漏检误检评估");
    }
  };

  const clearLabelFile = () => {
    state.labelFile = null;
    elements.labelInput.value = "";
    elements.labelMeta.textContent = "未选择标注文件";
    elements.labelClearButton.hidden = true;

    if (state.file) {
      resetResult();
    }
  };

  const renderDetections = (detections) => {
    if (!Array.isArray(detections) || detections.length === 0) {
      renderTableMessage("未检测到目标");
      return;
    }

    elements.resultTableBody.textContent = "";

    detections.forEach((detection, index) => {
      const row = document.createElement("tr");
      const bbox = Array.isArray(detection.bbox)
        ? `[${detection.bbox.join(", ")}]`
        : "—";
      const confidence = Number(detection.confidence);

      const values = [
        detection.id ?? index + 1,
        detection.class_name || "unknown",
        Number.isFinite(confidence) ? confidence.toFixed(3) : "—",
        bbox
      ];

      values.forEach((value) => {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.appendChild(cell);
      });

      const statusCell = document.createElement("td");
      const statusBadge = document.createElement("span");
      const status = detection.evaluation_status || "UNASSESSED";
      const statusLabels = {
        TP: "TP 正确",
        FP: "FP 误检",
        UNASSESSED: "待评估"
      };
      statusBadge.className = `detection-status ${status.toLowerCase()}`;
      statusBadge.textContent = statusLabels[status] || status;
      if (detection.matched_iou != null) {
        statusBadge.title = `匹配 IoU：${Number(detection.matched_iou).toFixed(3)}`;
      }
      statusCell.appendChild(statusBadge);
      row.appendChild(statusCell);

      elements.resultTableBody.appendChild(row);
    });
  };

  const renderAnalytics = (statistics = {}, evaluation = null) => {
    elements.analysisPanel.hidden = false;

    elements.statTargetCount.textContent = statistics.target_count ?? 0;
    elements.statAverageConfidence.textContent = Number(
      statistics.average_confidence ?? 0
    ).toFixed(3);
    elements.statClassCount.textContent = statistics.class_count ?? 0;
    elements.statInferenceTime.textContent = Number(
      statistics.inference_ms ?? 0
    ).toFixed(1);
    elements.statMinConfidence.textContent = Number(
      statistics.min_confidence ?? 0
    ).toFixed(3);
    elements.statMaxConfidence.textContent = Number(
      statistics.max_confidence ?? 0
    ).toFixed(3);

    elements.classDistribution.textContent = "";
    const distribution = statistics.class_distribution || [];
    if (distribution.length === 0) {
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
      elements.evaluationMode.textContent = "推理统计";
      elements.evaluationEmpty.hidden = false;
      elements.evaluationBlock.hidden = true;
      return;
    }

    elements.evaluationMode.textContent = "真实标注评估";
    elements.evaluationEmpty.hidden = true;
    elements.evaluationBlock.hidden = false;
    elements.evalTp.textContent = evaluation.tp ?? 0;
    elements.evalFp.textContent = evaluation.fp ?? 0;
    elements.evalFn.textContent = evaluation.fn ?? 0;
    elements.evalPrecision.textContent = Number(evaluation.precision ?? 0).toFixed(3);
    elements.evalRecall.textContent = Number(evaluation.recall ?? 0).toFixed(3);
    elements.evalF1.textContent = Number(evaluation.f1_score ?? 0).toFixed(3);
    elements.evalMeanIou.textContent = Number(
      evaluation.mean_matched_iou ?? 0
    ).toFixed(3);
    elements.iouThresholdText.textContent =
      `匹配阈值：IoU ≥ ${Number(evaluation.iou_threshold ?? 0.5).toFixed(2)}`;

    elements.missedTargetsList.textContent = "";
    const missedTargets = evaluation.missed_targets || [];
    if (missedTargets.length === 0) {
      const empty = document.createElement("p");
      empty.textContent = "没有漏检目标";
      elements.missedTargetsList.appendChild(empty);
    } else {
      missedTargets.forEach((target) => {
        const row = document.createElement("div");
        row.className = "missed-target-row";

        const name = document.createElement("span");
        name.textContent = `FN · ${target.class_name}`;
        const bbox = document.createElement("code");
        bbox.textContent = `[${target.bbox.join(", ")}]`;

        row.append(name, bbox);
        elements.missedTargetsList.appendChild(row);
      });
    }
  };

  const parseResponse = async (response) => {
    try {
      return await response.json();
    } catch {
      throw new Error(`后端返回了无法解析的数据（HTTP ${response.status}）`);
    }
  };

  const runDetection = async () => {
    if (!state.file || state.detecting) return;

    state.detecting = true;
    elements.detectButton.classList.add("loading");
    elements.detectButton.disabled = true;
    elements.resultVisual.classList.remove("has-result");
    elements.analysisPanel.hidden = true;
    renderTableMessage("模型推理中...");
    setStatus("loading", "检测中... 正在调用 YOLO26 模型");

    const formData = new FormData();
    formData.append("image", state.file);
    if (state.labelFile) {
      formData.append("label", state.labelFile);
    }

    try {
      const predictUrl = elements.body.dataset.predictUrl || "/predict";
      const response = await fetch(predictUrl, {
        method: "POST",
        body: formData
      });
      const data = await parseResponse(response);

      if (!response.ok || !data.success) {
        throw new Error(data.message || `检测请求失败（HTTP ${response.status}）`);
      }

      if (!data.result_image) {
        throw new Error("后端未返回检测结果图片");
      }

      // 添加时间戳，避免浏览器复用同名结果图片的缓存。
      const separator = data.result_image.includes("?") ? "&" : "?";
      elements.resultImage.src = `${data.result_image}${separator}t=${Date.now()}`;
      elements.resultVisual.classList.add("has-result");
      renderDetections(data.detections);
      renderAnalytics(data.statistics, data.evaluation);

      const evaluationMessage = data.evaluation
        ? `${data.message}；TP ${data.evaluation.tp} / FP ${data.evaluation.fp} / FN ${data.evaluation.fn}`
        : data.message;
      setStatus(
        "success",
        evaluationMessage || `检测完成，共识别到 ${data.detections?.length || 0} 个目标`
      );
    } catch (error) {
      elements.resultVisual.classList.remove("has-result");
      elements.resultImage.removeAttribute("src");

      const isNetworkError = error instanceof TypeError;
      const message = isNetworkError
        ? "无法连接后端，请确认 Flask 服务已启动"
        : error.message || "检测失败，请稍后重试";
      showError(message, true);
    } finally {
      elements.detectButton.classList.remove("loading");
      elements.detectButton.disabled = false;
      state.detecting = false;
    }
  };

  const bindUpload = () => {
    elements.dropZone.addEventListener("click", () => elements.imageInput.click());
    elements.imageInput.addEventListener("change", (event) => {
      loadFile(event.target.files[0]);
    });
    elements.labelSelectButton.addEventListener("click", () => {
      elements.labelInput.click();
    });
    elements.labelInput.addEventListener("change", (event) => {
      loadLabelFile(event.target.files[0]);
    });
    elements.labelClearButton.addEventListener("click", clearLabelFile);

    ["dragenter", "dragover", "dragleave", "drop"].forEach((eventName) => {
      document.addEventListener(eventName, (event) => {
        event.preventDefault();
        event.stopPropagation();
      });
    });

    ["dragenter", "dragover"].forEach((eventName) => {
      elements.dropZone.addEventListener(eventName, () => {
        elements.dropZone.classList.add("drag-active");
      });
    });

    ["dragleave", "drop"].forEach((eventName) => {
      elements.dropZone.addEventListener(eventName, () => {
        elements.dropZone.classList.remove("drag-active");
      });
    });

    elements.dropZone.addEventListener("drop", (event) => {
      const [file] = event.dataTransfer.files;
      loadFile(file);
    });

    elements.detectButton.addEventListener("click", runDetection);
  };

  const bindMobileMenu = () => {
    elements.menuToggle.addEventListener("click", () => {
      const open = elements.body.classList.toggle("menu-open");
      elements.menuToggle.setAttribute("aria-expanded", String(open));
      elements.menuToggle.setAttribute("aria-label", open ? "关闭导航菜单" : "打开导航菜单");
    });

    elements.navLinks.forEach((link) => {
      link.addEventListener("click", () => {
        elements.body.classList.remove("menu-open");
        elements.menuToggle.setAttribute("aria-expanded", "false");
        elements.menuToggle.setAttribute("aria-label", "打开导航菜单");
      });
    });
  };

  const animateMetric = (element) => {
    if (element.dataset.animated === "true") return;

    element.dataset.animated = "true";
    const target = Number(element.dataset.value);
    const decimals = Number(element.dataset.decimals || 0);
    const suffix = element.dataset.suffix || "";
    const duration = 1100;
    const startTime = performance.now();

    const update = (now) => {
      const elapsed = Math.min((now - startTime) / duration, 1);
      const eased = 1 - Math.pow(1 - elapsed, 3);
      const value = target * eased;
      element.textContent = `${value.toFixed(decimals)}${suffix}`;

      if (elapsed < 1) {
        requestAnimationFrame(update);
      } else {
        element.textContent = `${target.toFixed(decimals)}${suffix}`;
      }
    };

    requestAnimationFrame(update);
  };

  const bindRevealAnimations = () => {
    const revealItems = document.querySelectorAll(".reveal");
    const metricValues = document.querySelectorAll(".metric-value");
    const scorePanel = document.querySelector(".score-panel");

    if (!("IntersectionObserver" in window)) {
      revealItems.forEach((item) => item.classList.add("in-view"));
      metricValues.forEach(animateMetric);
      scorePanel?.classList.add("in-view");
      return;
    }

    const observer = new IntersectionObserver(
      (entries, currentObserver) => {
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
      },
      { threshold: 0.14, rootMargin: "0px 0px -40px" }
    );

    revealItems.forEach((item) => observer.observe(item));

    const scoreObserver = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          scorePanel.classList.add("in-view");
          scoreObserver.disconnect();
        }
      },
      { threshold: 0.35 }
    );

    if (scorePanel) scoreObserver.observe(scorePanel);
  };

  const updateActiveNavigation = () => {
    const sections = ["overview", "demo", "results", "pipeline", "summary"]
      .map((id) => document.getElementById(id))
      .filter(Boolean);
    const scrollPosition = window.scrollY + 150;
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

    elements.backToTop.addEventListener("click", () => {
      window.scrollTo({ top: 0, behavior: "smooth" });
    });

    document.querySelectorAll('a[href="#"]').forEach((link) => {
      link.addEventListener("click", (event) => event.preventDefault());
    });
  };

  const init = () => {
    bindUpload();
    bindMobileMenu();
    bindRevealAnimations();
    bindScrollUi();
  };

  window.addEventListener("DOMContentLoaded", init);
  window.addEventListener("beforeunload", () => {
    if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
  });
})();
