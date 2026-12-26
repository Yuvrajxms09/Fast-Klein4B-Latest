(() => {
  "use strict";

  const WIDTH = 576;
  const HEIGHT = 384;
  const THROTTLE_MS = 75;
  const HEADER_BYTES = 4;

  const canvas = document.querySelector("#image-canvas");
  const ctx = canvas.getContext("2d", { alpha: false });
  const dropZone = document.querySelector("#drop-zone");
  const emptyState = document.querySelector("#empty-state");
  const fileInput = document.querySelector("#file-input");
  const promptInput = document.querySelector("#prompt-input");
  const undoButton = document.querySelector("#undo-button");
  const downloadButton = document.querySelector("#download-button");
  const metricsButton = document.querySelector("#metrics-button");
  const connectionState = document.querySelector("#connection-state");
  const statusLine = document.querySelector("#status-line");
  const pendingIndicator = document.querySelector("#pending-indicator");
  const diagnosticMode = document.querySelector("#diagnostic-mode");
  const diagnosticFrames = document.querySelector("#diagnostic-frames");
  const diagnosticE2E = document.querySelector("#diagnostic-e2e");
  const diagnosticInference = document.querySelector("#diagnostic-inference");
  const historyStrip = document.querySelector("#history-strip");
  const historyCount = document.querySelector("#history-count");

  const state = {
    socket: null,
    sessionId: null,
    baseGeneration: 0,
    nextRevision: 0,
    lastSentRevision: 0,
    lastPresentedRevision: 0,
    historyDepth: 0,
    throttleOpen: false,
    pendingInput: null,
    inputRecords: new Map(),
    metrics: [],
    waiters: new Map(),
    hasImage: false,
    composing: false,
    lastAcceptedThumbnail: null,
  };
  window.__realtimeMetrics = state.metrics;

  function setConnection(text, className = "") {
    connectionState.textContent = text;
    connectionState.className = `status ${className}`;
  }

  function setStatus(text) { statusLine.textContent = text; }

  function now() { return performance.now(); }

  function wsUrl() {
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    return `${scheme}://${location.host}/ws`;
  }

  function sendJson(payload) {
    if (!state.socket || state.socket.readyState !== WebSocket.OPEN) return false;
    state.socket.send(JSON.stringify(payload));
    return true;
  }

  function sendPendingEdit() {
    const pending = state.pendingInput;
    if (!pending || pending.revision <= state.lastSentRevision || !state.hasImage) return;
    const sentAt = now();
    state.lastSentRevision = pending.revision;
    state.inputRecords.set(pending.revision, {
      revision: pending.revision,
      inputEventMs: pending.inputEventMs,
      throttleDelayMs: sentAt - pending.inputEventMs,
      websocketSendMs: sentAt,
      promptLength: pending.prompt.length,
    });
    sendJson({
      type: "edit",
      base_generation: state.baseGeneration,
      revision: pending.revision,
      prompt: pending.prompt,
    });
  }

  function scheduleEdit(inputEventMs) {
    if (!state.hasImage || state.composing) return;
    const prompt = promptInput.value;
    const revision = ++state.nextRevision;
    state.pendingInput = { prompt, revision, inputEventMs };
    pendingIndicator.hidden = false;

    if (!state.throttleOpen) {
      state.throttleOpen = true;
      sendPendingEdit();
      window.setTimeout(() => {
        state.throttleOpen = false;
        if (state.pendingInput && state.pendingInput.revision > state.lastSentRevision) {
          sendPendingEdit();
        }
      }, THROTTLE_MS);
    }
  }

  function flushEdit() {
    if (state.pendingInput && state.pendingInput.revision > state.lastSentRevision) {
      sendPendingEdit();
    }
  }

  function drawCover(bitmap) {
    const scale = Math.max(WIDTH / bitmap.width, HEIGHT / bitmap.height);
    const drawWidth = bitmap.width * scale;
    const drawHeight = bitmap.height * scale;
    const x = (WIDTH - drawWidth) / 2;
    const y = (HEIGHT - drawHeight) / 2;
    ctx.fillStyle = "#090a0c";
    ctx.fillRect(0, 0, WIDTH, HEIGHT);
    ctx.drawImage(bitmap, x, y, drawWidth, drawHeight);
  }

  async function showLocalFile(file) {
    const bitmap = await createImageBitmap(file);
    drawCover(bitmap);
    bitmap.close();
    state.lastAcceptedThumbnail = canvas.toDataURL("image/jpeg", 0.75);
    historyStrip.replaceChildren();
    historyCount.textContent = "0 images";
    state.hasImage = true;
    emptyState.hidden = true;
    promptInput.disabled = true;
    undoButton.disabled = true;
    downloadButton.disabled = true;
  }

  async function uploadFile(file) {
    if (!file || !state.socket || state.socket.readyState !== WebSocket.OPEN) return;
    try {
      await showLocalFile(file);
      const uploadId = crypto.randomUUID();
      sendJson({ type: "upload_start", upload_id: uploadId, bytes: file.size });
      const bytes = new Uint8Array(await file.arrayBuffer());
      const chunkSize = 256 * 1024;
      for (let offset = 0; offset < bytes.length; offset += chunkSize) {
        state.socket.send(bytes.slice(offset, Math.min(offset + chunkSize, bytes.length)));
      }
      sendJson({ type: "upload_end", upload_id: uploadId });
      setStatus("Preparing the 576 × 384 reference…");
    } catch (error) {
      setStatus(`Upload failed: ${error.message}`);
    }
  }

  function resolveWaiter(revision, metric) {
    const waiter = state.waiters.get(revision);
    if (!waiter) return;
    state.waiters.delete(revision);
    waiter(metric);
  }

  function waitForRevision(revision, timeoutMs = 10000) {
    if (state.metrics.some((item) => item.revision === revision && item.kind === "present")) {
      return Promise.resolve(state.metrics.find((item) => item.revision === revision && item.kind === "present"));
    }
    return new Promise((resolve, reject) => {
      const timer = window.setTimeout(() => {
        state.waiters.delete(revision);
        reject(new Error(`revision ${revision} was not presented before timeout`));
      }, timeoutMs);
      state.waiters.set(revision, (metric) => {
        window.clearTimeout(timer);
        resolve(metric);
      });
    });
  }
  window.realtimeWaitForRevision = waitForRevision;

  async function handlePreview(message) {
    if (message.data.byteLength < HEADER_BYTES) return;
    const view = new DataView(message.data);
    const headerLength = view.getUint32(0);
    if (HEADER_BYTES + headerLength > message.data.byteLength) return;
    const headerBytes = new Uint8Array(message.data, HEADER_BYTES, headerLength);
    const metadata = JSON.parse(new TextDecoder().decode(headerBytes));
    const payload = message.data.slice(HEADER_BYTES + headerLength);
    if (metadata.frame_type === "download") {
      const blob = new Blob([payload], { type: metadata.mime || "image/png" });
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = "klein-accepted.png";
      anchor.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      return;
    }
    if (metadata.frame_type !== "preview") return;

    const receivedMs = now();
    const record = state.inputRecords.get(metadata.revision) || {
      revision: metadata.revision,
      inputEventMs: receivedMs,
      throttleDelayMs: null,
      websocketSendMs: null,
    };
    record.responseReceivedMs = receivedMs;
    const bitmap = await createImageBitmap(new Blob([payload], { type: "image/jpeg" }));
    record.imageDecodedMs = now();

    await new Promise((resolve) => requestAnimationFrame(resolve));
    const currentBase = state.baseGeneration;
    const staleBeforeDraw = metadata.base_generation < currentBase ||
      (!metadata.accepted && metadata.base_generation !== currentBase) ||
      (!metadata.accepted && metadata.revision < state.lastPresentedRevision);
    if (staleBeforeDraw) {
      bitmap.close();
      sendJson({ type: "ack", base_generation: metadata.base_generation, revision: metadata.revision, discarded: true });
      return;
    }
    const drawStart = now();
    if (metadata.accepted && state.lastAcceptedThumbnail) {
      const thumbnail = document.createElement("img");
      thumbnail.className = "history-thumb";
      thumbnail.src = state.lastAcceptedThumbnail;
      thumbnail.alt = "Committed image history";
      historyStrip.prepend(thumbnail);
      while (historyStrip.children.length > 10) historyStrip.lastElementChild.remove();
    }
    ctx.drawImage(bitmap, 0, 0, WIDTH, HEIGHT);
    const drawEnd = now();
    await new Promise((resolve) => requestAnimationFrame(resolve));
    const presented = now();
    bitmap.close();

    if (metadata.accepted) {
      state.baseGeneration = metadata.accepted_base_generation || metadata.base_generation;
      state.nextRevision = 0;
      state.lastSentRevision = 0;
      state.lastPresentedRevision = 0;
      state.pendingInput = null;
      promptInput.value = "";
      state.historyDepth = Number(metadata.history_depth ?? 1);
      state.lastAcceptedThumbnail = canvas.toDataURL("image/jpeg", 0.75);
      historyCount.textContent = `${state.historyDepth} image${state.historyDepth === 1 ? "" : "s"}`;
      undoButton.disabled = state.historyDepth < 1;
      setStatus("Accepted. Describe the next edit.");
    } else {
      state.lastPresentedRevision = Math.max(state.lastPresentedRevision, metadata.revision);
      pendingIndicator.hidden = metadata.revision >= state.lastSentRevision;
      setStatus("Preview updated. Press Enter to accept, or keep typing.");
    }
    state.hasImage = true;
    emptyState.hidden = true;
    const serverTiming = metadata.timing || {};
    const metric = {
      kind: "present",
      baseGeneration: metadata.base_generation,
      revision: metadata.revision,
      accepted: Boolean(metadata.accepted),
      inputEventMs: record.inputEventMs,
      throttleDelayMs: record.throttleDelayMs,
      websocketSendMs: record.websocketSendMs,
      responseReceivedMs: record.responseReceivedMs,
      imageDecodedMs: record.imageDecodedMs,
      canvasDrawStartMs: drawStart,
      canvasDrawEndMs: drawEnd,
      presentationMs: presented,
      e2eMs: presented - record.inputEventMs,
      inferenceWallMs: serverTiming.inference_wall_ms,
      inferenceCudaMs: serverTiming.inference_cuda_ms,
      schedulingDelayMs: serverTiming.scheduling_delay_ms,
      jpegBytes: metadata.payload_bytes,
      serverTiming,
    };
    state.metrics.push(metric);
    diagnosticFrames.textContent = String(state.metrics.filter((item) => item.kind === "present").length);
    diagnosticE2E.textContent = `${metric.e2eMs.toFixed(1)} ms`;
    diagnosticInference.textContent = metric.inferenceWallMs == null ? "—" : `${Number(metric.inferenceWallMs).toFixed(1)} ms`;
    sendJson({ type: "ack", base_generation: metadata.base_generation, revision: metadata.revision });
    sendJson({ type: "metrics", record: metric });
    resolveWaiter(metadata.revision, metric);
  }

  function connect() {
    const socket = new WebSocket(wsUrl());
    socket.binaryType = "arraybuffer";
    state.socket = socket;
    setConnection("Connecting");
    socket.onopen = () => {
      setConnection("Connected", "ready");
      sendJson({ type: "hello" });
      setStatus("Upload one image. Edit previews update as you type.");
    };
    socket.onmessage = async (event) => {
      try {
        if (typeof event.data === "string") {
          const payload = JSON.parse(event.data);
          if (payload.type === "connected") {
            state.sessionId = payload.session_id;
            diagnosticMode.textContent = payload.simulated ? "CPU simulation" : "V3 GPU";
          } else if (payload.type === "ready") {
            state.baseGeneration = payload.base_generation;
            state.nextRevision = 0;
            state.lastSentRevision = 0;
            state.lastPresentedRevision = 0;
            state.historyDepth = payload.history_depth || 0;
            historyCount.textContent = `${state.historyDepth} image${state.historyDepth === 1 ? "" : "s"}`;
            promptInput.disabled = false;
            undoButton.disabled = state.historyDepth < 1;
            downloadButton.disabled = false;
            setStatus("Ready. Start typing an edit.");
          } else if (payload.type === "cleared") {
            promptInput.value = "";
            pendingIndicator.hidden = true;
            setStatus("Draft discarded. The accepted image is unchanged.");
          } else if (payload.type === "error") {
            setStatus(payload.error || "Request failed");
          } else if (payload.type === "pong") {
            setStatus("Connection is healthy.");
          }
        } else {
          await handlePreview(event);
        }
      } catch (error) {
        setStatus(`Response error: ${error.message}`);
      }
    };
    socket.onclose = () => {
      setConnection("Disconnected", "error");
      promptInput.disabled = true;
      setStatus("Disconnected. Reconnect and upload the image again.");
    };
    socket.onerror = () => setConnection("Connection error", "error");
  }

  promptInput.addEventListener("compositionstart", () => { state.composing = true; });
  promptInput.addEventListener("compositionend", () => {
    state.composing = false;
    scheduleEdit(now());
  });
  promptInput.addEventListener("input", () => scheduleEdit(now()));
  promptInput.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      promptInput.value = "";
      state.pendingInput = null;
      sendJson({ type: "escape", base_generation: state.baseGeneration });
    } else if (event.key === "Enter" && !event.isComposing) {
      event.preventDefault();
      flushEdit();
      if (state.pendingInput && state.pendingInput.prompt.trim()) {
        sendJson({
          type: "accept",
          base_generation: state.baseGeneration,
          revision: state.pendingInput.revision,
        });
      }
    }
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && document.activeElement !== promptInput) {
      promptInput.value = "";
      state.pendingInput = null;
      sendJson({ type: "escape", base_generation: state.baseGeneration });
    }
  });

  fileInput.addEventListener("change", () => uploadFile(fileInput.files[0]));
  dropZone.addEventListener("dragover", (event) => { event.preventDefault(); dropZone.classList.add("dragging"); });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragging"));
  dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragging");
    const file = [...event.dataTransfer.files].find((item) => item.type.startsWith("image/"));
    uploadFile(file);
  });
  undoButton.addEventListener("click", () => sendJson({ type: "undo", base_generation: state.baseGeneration }));
  downloadButton.addEventListener("click", () => sendJson({ type: "download" }));
  metricsButton.addEventListener("click", () => {
    const blob = new Blob([JSON.stringify({ mode: diagnosticMode.textContent, records: state.metrics }, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "klein-realtime-browser-metrics.json";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  connect();
})();
