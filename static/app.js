const elements = {
  video: document.getElementById("video"),
  canvas: document.getElementById("captureCanvas"),
  cameraStage: document.getElementById("cameraStage"),
  cameraPlaceholder: document.getElementById("cameraPlaceholder"),
  cameraState: document.getElementById("cameraState"),
  startCameraButton: document.getElementById("startCameraButton"),
  captureButton: document.getElementById("captureButton"),
  fileInput: document.getElementById("fileInput"),
  peopleCount: document.getElementById("peopleCount"),
  imageCount: document.getElementById("imageCount"),
  modelName: document.getElementById("modelName"),
  reloadButton: document.getElementById("reloadButton"),
  resultState: document.getElementById("resultState"),
  emptyResult: document.getElementById("emptyResult"),
  resultContent: document.getElementById("resultContent"),
  previewImage: document.getElementById("previewImage"),
  predictedClass: document.getElementById("predictedClass"),
  confidenceValue: document.getElementById("confidenceValue"),
  confidenceFill: document.getElementById("confidenceFill"),
  similarityText: document.getElementById("similarityText"),
  rankingList: document.getElementById("rankingList"),
  correctClass: document.getElementById("correctClass"),
  feedbackButton: document.getElementById("feedbackButton"),
  feedbackStatus: document.getElementById("feedbackStatus"),
  toast: document.getElementById("toast"),
  loadingLayer: document.getElementById("loadingLayer"),
  loadingText: document.getElementById("loadingText"),
};

let stream = null;
let currentImageData = "";
let currentResult = null;
let classes = [];
let toastTimer = null;

function setLoading(visible, text = "正在分析人脸...") {
  elements.loadingLayer.hidden = !visible;
  elements.loadingText.textContent = text;
}

function showToast(message, isError = false) {
  clearTimeout(toastTimer);
  elements.toast.textContent = message;
  elements.toast.classList.toggle("error", isError);
  elements.toast.classList.add("show");
  toastTimer = setTimeout(() => elements.toast.classList.remove("show"), 3200);
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  let payload;
  try {
    payload = await response.json();
  } catch {
    throw new Error("服务器返回了无法解析的内容");
  }
  if (!response.ok || payload.ok === false) {
    throw new Error(payload.error || `请求失败 (${response.status})`);
  }
  return payload;
}

async function loadStatus() {
  try {
    const status = await requestJson("/api/status");
    classes = status.classes || [];
    elements.peopleCount.textContent = status.people;
    elements.imageCount.textContent = status.images;
    elements.modelName.textContent = status.model;
    elements.correctClass.innerHTML = "";
    for (const item of classes) {
      const option = document.createElement("option");
      option.value = item.name;
      option.textContent = `${item.name}（${item.count} 张）`;
      elements.correctClass.appendChild(option);
    }
  } catch (error) {
    elements.modelName.textContent = "加载失败";
    showToast(error.message, true);
  }
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    showToast("当前浏览器不支持摄像头接口", true);
    return;
  }
  try {
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
    }
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });
    elements.video.srcObject = stream;
    await elements.video.play();
    elements.cameraStage.classList.add("has-video");
    elements.cameraState.textContent = "摄像头运行中";
    elements.cameraState.classList.add("active");
    elements.captureButton.disabled = false;
    elements.startCameraButton.textContent = "重新打开摄像头";
  } catch (error) {
    const message =
      error.name === "NotAllowedError"
        ? "摄像头权限被拒绝，请在浏览器设置中允许访问"
        : "无法打开摄像头，请检查设备或改用上传图片";
    showToast(message, true);
  }
}

function captureFrame() {
  if (!stream || elements.video.videoWidth === 0) {
    showToast("摄像头尚未准备好", true);
    return null;
  }
  const maxSide = 1280;
  const sourceWidth = elements.video.videoWidth;
  const sourceHeight = elements.video.videoHeight;
  const scale = Math.min(1, maxSide / Math.max(sourceWidth, sourceHeight));
  elements.canvas.width = Math.round(sourceWidth * scale);
  elements.canvas.height = Math.round(sourceHeight * scale);
  const context = elements.canvas.getContext("2d");
  context.save();
  context.translate(elements.canvas.width, 0);
  context.scale(-1, 1);
  context.drawImage(
    elements.video,
    0,
    0,
    elements.canvas.width,
    elements.canvas.height
  );
  context.restore();
  return elements.canvas.toDataURL("image/jpeg", 0.9);
}

async function predictImage(imageData) {
  currentImageData = imageData;
  currentResult = null;
  elements.previewImage.src = imageData;
  elements.emptyResult.hidden = true;
  elements.resultContent.hidden = false;
  elements.resultState.textContent = "分析中";
  elements.feedbackStatus.textContent = "";
  elements.feedbackStatus.className = "feedback-status";
  setLoading(true, "正在检测并识别人脸...");
  try {
    const result = await requestJson("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_data: imageData }),
    });
    currentResult = result;
    renderResult(result);
  } catch (error) {
    elements.resultState.textContent = "识别失败";
    elements.predictedClass.textContent = "未识别";
    elements.confidenceValue.textContent = "--";
    elements.confidenceFill.style.width = "0%";
    elements.similarityText.textContent = error.message;
    elements.rankingList.innerHTML = "";
    showToast(error.message, true);
  } finally {
    setLoading(false);
  }
}

function renderResult(result) {
  const predictionBlock = elements.predictedClass.closest(".prediction-block");
  predictionBlock.classList.toggle("is-unknown", Boolean(result.is_unknown));
  elements.predictedClass.textContent = result.predicted_class;
  elements.confidenceValue.textContent = `${(result.confidence * 100).toFixed(1)}%`;
  elements.confidenceFill.style.width = `${Math.max(
    3,
    Math.min(100, result.confidence * 100)
  )}%`;
  elements.similarityText.textContent = `特征相似度：${result.similarity.toFixed(
    3
  )}${result.is_unknown ? "（低于可信阈值）" : ""}`;
  elements.resultState.textContent = result.is_unknown ? "低置信度" : "识别完成";
  elements.rankingList.innerHTML = "";
  result.ranking.forEach((item, index) => {
    const row = document.createElement("div");
    row.className = "ranking-item";
    row.innerHTML = `
      <span class="ranking-number">TOP ${index + 1}</span>
      <span class="ranking-name"></span>
      <span class="ranking-score">${(item.probability * 100).toFixed(1)}%</span>
    `;
    row.querySelector(".ranking-name").textContent = item.class;
    elements.rankingList.appendChild(row);
  });
  const preferred =
    result.best_match && classes.some((item) => item.name === result.best_match)
      ? result.best_match
      : classes[0]?.name || "";
  elements.correctClass.value = preferred;
}

async function submitFeedback() {
  if (!currentImageData || !currentResult) {
    showToast("请先识别一张图片", true);
    return;
  }
  const correctClass = elements.correctClass.value;
  if (!correctClass) {
    showToast("请选择正确的回答人物", true);
    return;
  }
  elements.feedbackStatus.textContent = "正在保存图片并更新模型...";
  elements.feedbackStatus.className = "feedback-status";
  elements.feedbackButton.disabled = true;
  setLoading(true, "正在保存纠正图片并更新模型...");
  try {
    const result = await requestJson("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image_data: currentImageData,
        correct_class: correctClass,
        previous_prediction: currentResult.predicted_class,
      }),
    });
    elements.feedbackStatus.textContent = `纠正成功：图片已保存到 ${result.saved_to}，模型已立即更新。`;
    elements.feedbackStatus.className = "feedback-status success";
    elements.predictedClass.textContent = result.new_prediction;
    elements.confidenceValue.textContent = `${(
      result.new_confidence * 100
    ).toFixed(1)}%`;
    elements.confidenceFill.style.width = `${Math.max(
      3,
      Math.min(100, result.new_confidence * 100)
    )}%`;
    elements.similarityText.textContent = `纠正后特征相似度：${result.new_similarity.toFixed(
      3
    )}`;
    const predictedBlock = elements.predictedClass.closest(".prediction-block");
    predictedBlock.classList.toggle(
      "is-unknown",
      result.new_prediction === "未知人物"
    );
    elements.resultState.textContent = "模型已纠正";
    showToast("纠正图片已加入训练目录，模型已更新");
    await loadStatus();
    elements.correctClass.value = correctClass;
  } catch (error) {
    elements.feedbackStatus.textContent = error.message;
    elements.feedbackStatus.className = "feedback-status error";
    showToast(error.message, true);
  } finally {
    elements.feedbackButton.disabled = false;
    setLoading(false);
  }
}

async function reloadModel() {
  elements.reloadButton.disabled = true;
  setLoading(true, "正在重新读取训练图片并计算人脸特征...");
  try {
    const status = await requestJson("/api/reload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    classes = status.classes || [];
    elements.peopleCount.textContent = status.people;
    elements.imageCount.textContent = status.images;
    elements.modelName.textContent = status.model;
    elements.correctClass.innerHTML = "";
    for (const item of classes) {
      const option = document.createElement("option");
      option.value = item.name;
      option.textContent = `${item.name}（${item.count} 张）`;
      elements.correctClass.appendChild(option);
    }
    showToast("训练目录已重新加载");
  } catch (error) {
    showToast(error.message, true);
  } finally {
    elements.reloadButton.disabled = false;
    setLoading(false);
  }
}

elements.startCameraButton.addEventListener("click", startCamera);
elements.captureButton.addEventListener("click", () => {
  const imageData = captureFrame();
  if (imageData) {
    predictImage(imageData);
  }
});
elements.fileInput.addEventListener("change", () => {
  const file = elements.fileInput.files?.[0];
  if (!file) {
    return;
  }
  if (!file.type.startsWith("image/")) {
    showToast("请选择图片文件", true);
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    showToast("图片不能超过 10 MB", true);
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    predictImage(String(reader.result));
    elements.fileInput.value = "";
  };
  reader.onerror = () => showToast("图片读取失败", true);
  reader.readAsDataURL(file);
});
elements.feedbackButton.addEventListener("click", submitFeedback);
elements.reloadButton.addEventListener("click", reloadModel);
window.addEventListener("beforeunload", () => {
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
  }
});

loadStatus();
