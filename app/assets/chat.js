"use strict";

const conversation = document.querySelector("#conversation");
const messages = document.querySelector("#messages");
const welcome = document.querySelector("#welcome");
const input = document.querySelector("#input");
const send = document.querySelector("#send");
const newChat = document.querySelector("#new-chat");
const form = document.querySelector("#composer");
const status = document.querySelector("#status");
const attachment = document.querySelector("#attachment");
const attachmentImage = document.querySelector("#attachment-image");
const notice = document.querySelector("#notice");
const rows = new Map();
const stateLabels = {
  loading: "加载模型中",
  ready: "模型就绪",
  capturing: "正在拍照",
  recording: "正在录音",
  transcribing: "正在识别语音",
  encoding: "正在分析照片",
  replying: "正在回复",
  busy: "正在回复",
  offline: "设备已断开",
  error: "模型启动失败",
};
let snapshot = null;
let etag = null;
let connected = false;
let polling = null;
let posting = false;
let postError = "";

function updateControls() {
  const state = !connected ? (snapshot ? "offline" : "loading") :
    snapshot.phase === "idle" ? snapshot.model : snapshot.phase;
  status.dataset.state = state;
  status.textContent = stateLabels[state] || stateLabels.offline;
  send.disabled = posting || state !== "ready" || !input.value.trim();
  newChat.disabled = posting || !connected || snapshot.phase !== "idle" ||
    (!snapshot.messages.length && !snapshot.pending_frame);
  const last = snapshot?.messages.at(-1);
  notice.textContent = postError || (last?.error ? "" : snapshot?.notice || "");
  notice.hidden = !notice.textContent;
}

function showPhoto(img, frame) {
  if (frame) {
    if (img.dataset.frame !== frame) img.src = "/api/frame/" + encodeURIComponent(frame);
  } else {
    img.removeAttribute("src");
  }
  img.dataset.frame = frame || "";
  img.hidden = !frame;
}

function makeRow(role) {
  const article = document.createElement("article");
  article.className = "message " + role;
  const label = document.createElement("span");
  label.className = "message-label";
  const photo = document.createElement("img");
  photo.className = "message-photo";
  photo.alt = "MaixCAM2 拍摄的照片";
  const body = document.createElement("p");
  body.className = "message-text";
  const details = document.createElement("p");
  details.className = "message-meta";
  article.append(label, photo, body, details);
  messages.append(article);
  return {article, label, photo, body, details};
}

function render() {
  const follow = conversation.scrollHeight - conversation.scrollTop - conversation.clientHeight < 90;
  const visible = new Set(snapshot.messages.map(message => message.id));
  for (const [id, row] of rows) {
    if (!visible.has(id)) {
      row.article.remove();
      rows.delete(id);
    }
  }
  for (const message of snapshot.messages) {
    if (!rows.has(message.id)) rows.set(message.id, makeRow(message.role));
    const row = rows.get(message.id);
    const pending = message.role === "assistant" && !message.metrics && !message.error;
    row.article.dataset.pending = String(pending);
    const label = message.role === "assistant" ? "Qwen" : message.source === "voice" ? "你 · 语音" : "你";
    if (row.label.textContent !== label) row.label.textContent = label;
    const text = message.content || (message.error ? "回复未完成。" : message.metrics ? "没有可显示的回复。" : "");
    if (row.body.textContent !== text) row.body.textContent = text;
    showPhoto(row.photo, message.frame);
    const info = [];
    if (message.error) info.push(message.error);
    if (message.metrics) {
      const result = message.metrics;
      if (result.dropped_turns) info.push("已省略较早的对话");
      if (result.finish === "length") info.push("已到本次回复上限");
      if (result.finish === "repeat") info.push("检测到重复，已提前结束");
      if (result.tokens > 2 && result.decode_tps > 0) info.push(result.decode_tps.toFixed(1) + " token/s");
    }
    row.details.classList.toggle("error", Boolean(message.error));
    row.details.hidden = !info.length;
    const details = info.join(" · ");
    if (row.details.textContent !== details) row.details.textContent = details;
  }
  welcome.hidden = snapshot.messages.length > 0;
  const lastUser = snapshot.messages.at(-2);
  const pendingFrame = snapshot.pending_frame === lastUser?.frame ? null : snapshot.pending_frame;
  showPhoto(attachmentImage, pendingFrame);
  attachment.hidden = !pendingFrame;
  if (follow) conversation.scrollTop = conversation.scrollHeight;
}

async function refresh() {
  if (polling) return polling;
  polling = (async () => {
    try {
      const headers = etag ? {"If-None-Match": etag} : {};
      const response = await fetch("/api/conversation", {headers, cache: "no-store", signal: AbortSignal.timeout(3000)});
      if (response.status !== 304) {
        if (!response.ok) throw new Error("设备连接失败");
        snapshot = await response.json();
        etag = response.headers.get("ETag");
        render();
      }
      connected = true;
    } catch {
      connected = false;
    } finally {
      polling = null;
      updateControls();
    }
  })();
  return polling;
}

async function post(path, body) {
  posting = true;
  postError = "";
  updateControls();
  try {
    const response = await fetch(path, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(5000),
    });
    if (!response.ok) throw new Error((await response.json()).error || "请求失败。");
    input.value = "";
  } catch (error) {
    postError = error.message || "设备连接失败。";
  } finally {
    await refresh();
    posting = false;
    updateControls();
  }
}

input.addEventListener("input", updateControls);
input.addEventListener("keydown", event => {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.keyCode === 229) return;
  event.preventDefault();
  if (!send.disabled) form.requestSubmit();
});
form.addEventListener("submit", event => {
  event.preventDefault();
  if (!send.disabled) post("/api/chat", {text: input.value.trim()});
});
newChat.addEventListener("click", () => post("/api/clear", {}));

async function poll() {
  await refresh();
  setTimeout(poll, connected && snapshot.phase !== "idle" ? 350 : 900);
}

poll();
