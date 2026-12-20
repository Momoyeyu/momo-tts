import {clearPreview, showPreview} from "./preview.js";

const get = id => document.getElementById(id);
const set = (id, value) => {
  if (get(id).textContent !== value) get(id).textContent = value;
};
const show = (id, visible) => { get(id).hidden = !visible; };
function el(tag, text, className) {
  const element = document.createElement(tag);
  if (text) element.textContent = text;
  if (className) element.className = className;
  return element;
}
function button(text, click) {
  const element = el("button", text, "momo-button");
  element.type = "button";
  element.onclick = click;
  return element;
}
const tabs = [...document.querySelectorAll("[data-engine]")];
const labels = {index: "IndexTTS", gpt: "GPT-SoVITS"};
const actions = {
  configure: "选择 GPU", install: "安装引擎", prepare: "准备模型", bootstrap: "启动网关",
  "set-reference": "保存参考音", deploy: "验证并发布", start: "启动", stop: "停止", restart: "重启",
  reload: "热重载", upgrade: "升级", rollback: "回滚", probe: "测试合成",
};
const stages = {
  queued: "等待中", checking: "检查主机", configuring: "配置引擎", environment: "准备运行环境",
  downloading: "下载模型", installing: "安装依赖", gateway: "启动网关", reference: "校验参考音",
  staging: "暂存候选版本", starting: "启动推理进程", verifying: "验证合成", switching: "切换版本",
  draining: "等待现有请求完成", stopping: "停止服务",
};
const fixes = {
  install: "检查主机依赖、设备和磁盘空间。重试会复用已下载的文件。",
  configure: "检查 GPU 是否可用、数据目录是否可写。", prepare: "检查主机依赖、网络和磁盘空间。重试会复用已下载的文件。",
  bootstrap: "检查用户级 systemd 和端口占用。", "set-reference": "请检查录音长度、音频格式和对应台词。",
  start: "检查网关和运行环境。", stop: "等待活跃请求结束后重试。", rollback: "确认有可用的上一版，并检查参考音。",
  probe: "检查网关、可用显存和参考音。", upgrade: "请检查本地代码版本、可用显存与依赖。",
};
const failureCodes = {
  timeout: "操作超时，请检查网络和服务状态。", busy: "请等待已有会话和合成请求结束，再重试。",
  gpu: "请确认设备在线、驱动可用，且有足够的空闲显存。", disk: "数据盘可用空间不足或只读。",
  permission: "部署账号没有读写权限，请检查数据目录。", network: "网络连接失败，请检查服务器的网络。",
  environment: "请打开主机环境，检查缺失的系统依赖。", reference: "请检查参考音格式和录音原话。",
  gateway: "网关未能启动，请检查端口和用户服务。",
  worker: "推理进程未通过试合成，请检查显存、模型文件与参考音。",
};
const fix = record => failureCodes[record.reason] || fixes[record.action] || "检查参考音和可用显存后重试。";
const requirements = {
  python: "需要 Python 3.11 或更高版本。", systemd: "在部署账号下启用用户级 systemd 服务。",
  storage: "选择有可用空间且服务账号可写的数据目录。", "nvidia-smi": "检查 NVIDIA 驱动和当前账号的设备访问权限。",
  uv: "安装引擎时自动补齐。", ffprobe: "请安装包含 ffprobe 的 FFmpeg。",
};
const hostLabels = {python: "Python", systemd: "用户级 systemd", storage: "数据目录", "nvidia-smi": "NVIDIA GPU"};
const maintenance = {
  start: "启动已有版本的网关。模型会在收到预热或合成请求时加载。",
  stop: "停止这个引擎。使用它的客户端将暂时无法合成语音。",
  restart: "重新启动当前服务。请先结束正在使用它的会话。",
  reload: "用当前检出的代码热重载推理进程，切换前会验证合成。",
  upgrade: "使用服务器当前检出的代码升级网关并发布。请先在服务器上更新代码。",
  rollback: "切换到上一版。验证通过后再接收新请求。",
  prepare: "检查依赖并补齐模型文件。请先结束正在使用它的会话。",
  bootstrap: "重新配置网关并检查用户服务。",
};

let session;
let selected = "index";
let editing = false;
let error = "";
let keyTimer;
let keyGeneration = 0;
let lastEnvironment = 0;
let refreshTimer;
let refreshing;
let updateId = 0;
const sheet = get("sheet");
const active = () => session?.engines[selected] || {};
const older = (left, right) => !left || left.updated_at < right?.updated_at;
function job(info) {
  // CLI operations run independently of the panel. The newest event wins.
  if (info.job?.state === "running") return info.job;
  return older(info.job, info.progress) ? info.progress : info.job;
}
function busy(engine) {
  return session.pending.has(engine) || job(session.engines[engine] || {})?.state === "running";
}
function describe(info) {
  if (info.status_unavailable) return ["状态未知", "error"];
  if (busy(info.engine)) return ["执行中", "busy"];
  if (info.online) return [info.resident ? "已加载" : "待命", "ok"];
  if (job(info)?.state === "failed") return ["需重试", "error"];
  if (info.active_slot && !info.gateway_online) return ["已停止", ""];
  if (info.active_slot && info.gateway_online) return ["引擎未就绪", "error"];
  if (info.bootstrapped) return ["等待发布", "busy"];
  return [info.configured ? "安装未完成" : "未安装", ""];
}

async function api(path, client, data, audio = false) {
  const post = data !== undefined;
  const response = await fetch("/api/" + path, {
    method: post ? "POST" : "GET", headers: {Authorization: "Bearer " + client.key,
      ...(post && {"Content-Type": "application/json"})},
    body: post ? JSON.stringify(data) : undefined, signal: client.cancel.signal,
    cache: "no-store", redirect: "error", credentials: "omit",
  });
  if (response.ok && audio) return response.blob();
  const result = await response.json().catch(() => null);
  if (!response.ok || result === null) {
    if (response.status === 401 && client === session) logout("请重新输入管理密钥。");
    throw new Error(typeof result?.detail === "string" ? result.detail : "管理服务暂时不可用，请刷新。");
  }
  return result;
}

function message(problem) {
  return problem instanceof TypeError ? "连接中断，请刷新状态后再试。" : problem.message;
}
function clearKey() {
  keyGeneration++;
  clearTimeout(keyTimer);
  get("key-value").value = "";
  show("key-value", false);
  set("key-feedback", "");
  set("show-key", "查看密钥");
}
function resetForms() {
  clearKey();
  clearPreview();
  editing = false;
  error = "";
  get("reference-form").reset();
  get("preview-form").reset();
  get("gpu-choices").replaceChildren();
  set("audio-name", "选择 WAV 或拖到这里");
}
function logout(reason = "") {
  session?.cancel.abort();
  session = null;
  clearTimeout(refreshTimer);
  sheet.close();
  resetForms();
  show("workspace", false);
  show("tools", false);
  show("login", true);
  set("login-error", reason);
  get("key").value = "";
  get("key").focus();
  // Drop host details and rendered logs as well as the in-memory session.
  for (const id of ["service-address", "storage-path", "logs", "requirements", "gpu-usage", "revision",
    "revision-details", "sessions", "space", "dialog-error", "action-error", "host-error", "sync-error"]) {
    get(id).replaceChildren();
  }
  get("data-root").value = "";
}
function schedule() {
  clearTimeout(refreshTimer);
  if (!session || document.hidden) return;
  const running = tabs.some(tab => busy(tab.dataset.engine));
  refreshTimer = setTimeout(() => refresh(), running ? 1350 : 9000);
}

async function refresh(force = false) {
  const client = session;
  if (!client || (refreshing === client && !force)) return;
  const id = ++updateId;
  refreshing = client;
  get("refresh").disabled = true;
  const environment = force || !client.host || Date.now() - lastEnvironment > 45000;
  try {
    const [list, storage, devices] = await Promise.all([
      api("status", client), api("storage", client),
      api(environment ? "environment" : "gpus", client).catch(() => null),
    ]);
    if (client !== session || id !== updateId) return;
    if (environment) {
      client.host = devices;
      lastEnvironment = Date.now();
    } else if (devices) client.host.gpus = devices;
    client.storage = storage;
    client.engines = Object.fromEntries(list.map(item => [item.engine, item]));
    set("sync-error", "");
    if (get("workspace").hidden) {
      show("workspace", true);
      show("tools", true);
      show("login", false);
      tabs[0].focus();
    }
    render();
  } catch (e) {
    if (client !== session || id !== updateId) return;
    if (get("workspace").hidden) logout(message(e));
    else set("sync-error", message(e));
  } finally {
    if (id === updateId) {
      refreshing = null;
      get("refresh").disabled = false;
      schedule();
    }
  }
}

show("http-note", !window.isSecureContext);
get("login-form").onsubmit = async event => {
  event.preventDefault();
  if (session) return;
  const key = get("key").value.trim();
  get("key").value = "";
  if (!/^[!-~]{1,256}$/.test(key)) return logout("管理密钥有误。");
  selected = "index";
  session = {key, cancel:new AbortController(), engines:{}, pending:new Set()};
  get("login-form").querySelector("button").disabled = true;
  set("login-error", "");
  await refresh(true);
  get("login-form").querySelector("button").disabled = false;
};
get("logout").onclick = () => logout();
get("refresh").onclick = () => refresh(true);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    clearKey();
    clearTimeout(refreshTimer);
  } else void refresh();
});
window.addEventListener("pagehide", () => logout());
for (const tab of tabs) {
  tab.onclick = () => {
    if (selected === tab.dataset.engine) return;
    selected = tab.dataset.engine;
    resetForms();
    render();
  };
}

function option(name, value, title, detail, checked) {
  const label = el("label");
  const radio = el("input");
  radio.type = "radio";
  radio.name = name;
  radio.value = value;
  radio.checked = radio.defaultChecked = checked;
  label.append(radio, el("span", title));
  if (detail) label.append(el("small", detail));
  return label;
}
for (const group of ["reference-language","preview-language"]) {
  for (const [id, title] of Object.entries({zh:"中文", en:"英语", ja:"日语"})) {
    get(group).append(option(group, id, title, "", id === "zh"));
  }
}

function renderHost(info) {
  const {host, storage} = session;
  const issues = host?.checks.filter(check => !check.ok && check.required) ?? [];
  const check = get("diagnostics");
  check.dataset.tone = host?.ok ? "ok" : "busy";
  set("check-label", !host ? "检查依赖" : host.ok ? "检查通过" : issues.length + " 项需处理");
  set("install-hint", !host?.ok ? "先在主机环境中检查依赖，再刷新。" : "");
  set("host-error", !host ? "无法读取环境状态。" : issues.map(c => hostLabels[c.name] || c.name).join("、"));
  set("space", host ? "剩余 " + host.free_gib + " GiB" : "");
  set("storage-path", storage.data_root);
  show("edit-storage", storage.editable);
  get("edit-storage").disabled = tabs.some(tab => busy(tab.dataset.engine));
  const devices = host?.gpus || [];
  const usage = devices.map(card => {
    const box = el("div");
    const row = el("div", null, "row");
    const used = card.free_mib !== null && card.total_mib ? card.total_mib - card.free_mib : null;
    const bound = info.gpu === card.uuid || String(info.gpu) === String(card.index);
    const label = "GPU " + card.index + " · " + card.name + (bound ? "（已选）" : "");
    row.append(el("span", label), el("span", used === null ? "显存未知" :
      "已用 " + (used / 1024).toFixed(1) + " / " + (card.total_mib / 1024).toFixed(1) + " GiB"));
    box.append(row);
    if (used !== null) {
      const bar = el("progress");
      bar.max = card.total_mib;
      bar.value = used;
      bar.setAttribute("aria-label", label + " 已用显存");
      box.append(bar);
    }
    return box;
  });
  const usageBox = get("gpu-usage");
  const scroll = usageBox.scrollTop;
  usageBox.replaceChildren(...usage);
  usageBox.scrollTop = scroll;
  const gpu = get("gpu-choices");
  const selectedGpu = gpu.querySelector(":checked")?.value;
  const chosen = devices.some(card => card.uuid === selectedGpu) ? selectedGpu : "auto";
  const options = [option("gpu", "auto", "自动选择", "优先选择空闲显存最多的设备", chosen === "auto")];
  for (const device of devices) {
    options.push(option("gpu", device.uuid, "GPU " + device.index + " · " + device.name,
      device.free_mib == null ? "显存未知" : "空闲 " + (device.free_mib / 1024).toFixed(1) + " GiB", chosen === device.uuid));
  }
  const focus = gpu.contains(document.activeElement);
  const position = gpu.scrollTop;
  gpu.replaceChildren(...options);
  gpu.scrollTop = position;
  if (focus) gpu.querySelector(":checked").focus({preventScroll:true});
}

function renderJob(info, running) {
  const record = job(info);
  const failure = record?.state === "failed";
  const progress = (info.progress?.action === record?.action || record?.action === "install")
    && info.progress?.state === "running" ? info.progress : null;
  const task = get("task");
  task.hidden = !record || !(failure || running);
  task.dataset.tone = failure ? "error" : "busy";
  if (task.hidden) return;
  const action = actions[record.action] || "当前操作";
  const hint = fix(record);
  const stage = stages[progress?.stage] || action;
  set("job-state", failure ? action + "失败。" + hint : "正在" + stage);
  set("percent", !failure && progress?.percent != null ? progress.percent + "%" : "");
  if (progress?.percent != null) get("job-progress").value = progress.percent;
  else get("job-progress").removeAttribute("value");
}

function render() {
  const info = active();
  const running = busy(selected);
  const installing = job(info)?.action === "install" && running;
  const incomplete = installing || !(info.active_slot || (info.configured && info.prepared && info.bootstrapped));
  const unknown = !!info.status_unavailable;
  const phase = unknown ? "unknown" : incomplete ? "installation"
    : editing || !info.reference_configured ? "reference-form"
    : !info.gateway_online ? "offline" : !info.online ? "publish" : "preview-form";
  const copy = {
    unknown: ["暂时无法读取引擎状态", "请刷新状态或查看最近的操作记录。"],
    installation: [running ? "正在安装 " + labels[selected] : info.configured ? "继续安装" : "安装 " + labels[selected],
      "安装依赖、下载模型并启动网关。期间可以切换引擎或离开页面。"],
    "reference-form": ["设置参考音", "请选一段清晰、没有背景音乐的单人录音。"],
    publish: ["发布引擎", "用已保存的参考音试合成。验证通过后即可在游戏内接入。"],
    offline: ["服务已停止", "启动后即可使用先前的配置。"],
    "preview-form": ["试听声音", info.resident ? "模型已加载，使用已保存的参考音合成。" :
      "首句会加载模型，可能需要稍等。空闲后自动释放显存。"],
  };
  for (const tab of tabs) {
    const id = tab.dataset.engine;
    tab.setAttribute("aria-pressed", String(id === selected));
    const [title, tone] = describe(session.engines[id]);
    const signal = tab.querySelector(".signal");
    signal.dataset.tone = tone;
    signal.textContent = title;
  }
  set("stage-heading", copy[phase][0]);
  set("stage-hint", copy[phase][1]);
  set("action-error", error);
  renderHost(info);
  renderJob(info, running);
  for (const name of ["installation","reference-form","publish","offline","preview-form"]) show(name, phase === name);
  show("configure-reference", !unknown && !incomplete && !editing);
  show("edit-reference", !!info.reference_configured);
  show("close-reference", editing && info.reference_configured);
  get("prompt").required = selected === "gpt";
  const reference = get("reference-form");
  for (const field of reference.querySelectorAll("input, textarea")) field.disabled = running;
  for (const field of get("preview-form").querySelectorAll("input")) field.disabled = running;
  show("optional", selected !== "gpt");
  const choice = get("gpu-choices").closest("fieldset");
  choice.hidden = !!info.configured;
  choice.disabled = running;
  const install = document.querySelector('[data-action="install"]');
  for (const control of document.querySelectorAll("[data-action], #reference-form button, #preview-form button, #edit-reference, #show-maintenance")) {
    control.disabled = running;
  }
  install.disabled = running || !session.host?.ok;
  install.textContent = running ? "安装中…" : job(info)?.state === "failed" ? "重试安装" :
    info.configured ? "继续安装" : "安装引擎";
  show("runtime", !!info.active_slot);
  set("sessions", String(info.sessions ?? 0));
  set("revision", info.revision?.slice(0, 12) || "—");
  show("connection", !!info.configured);
  if (!info.configured) clearKey();
  set("service-address", location.origin + "/" + selected);
  const [title, tone] = describe(info);
  set("client-status", title);
  get("client-status").dataset.tone = tone;
  const local = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
  const hint = local ? "本机专用。跨设备请使用局域网或 HTTPS 地址。" :
    "在游戏的语音合成设置中填入地址和 API 密钥。";
  set("client-hint", info.configured ? hint : "安装完成后可查看服务地址和 API 密钥。");
}

function displaySheet(id, title) {
  for (const name of ["checks", "history", "storage-form", "maintenance", "confirmation"]) show(name, name === id);
  set("sheet-title", title);
  set("dialog-error", "");
  if (!sheet.open) sheet.showModal();
  sheet.scrollTop = 0;
}

get("close-sheet").onclick = () => sheet.close();
get("cancel").onclick = () => sheet.close();
function checks() {
  const host = session.host;
  const items = (host?.checks || []).map(item => {
    const line = el("li", "", "row");
    const result = el("span", item.ok ? "可用" : item.required ? "需处理" : "自动安装");
    result.dataset.tone = item.ok ? "ok" : item.required ? "error" : "busy";
    line.append(el("span", hostLabels[item.name] || item.name), result);
    if (!item.ok) line.append(el("small", requirements[item.name] || "请在主机上安装并检查 " + item.name + " 命令。"));
    return line;
  });
  get("requirements").replaceChildren(...items);
  displaySheet("checks", "主机环境");
  if (!host) set("dialog-error", "无法检查主机，请关闭后刷新。");
}
get("diagnostics").onclick = checks;

get("edit-storage").onclick = () => {
  get("data-root").value = session.storage.data_root;
  displaySheet("storage-form", "更改目录");
  get("data-root").focus();
};
get("storage-form").onsubmit = async event => {
  event.preventDefault();
  const client = session;
  const submit = get("storage-form").querySelector("button");
  submit.disabled = true;
  try {
    const storage = await api("storage", client, {data_root:get("data-root").value.trim()});
    if (session !== client) return;
    session.storage = storage;
    sheet.close();
    render();
    await refresh(true);
  } catch (e) {
    if (client === session) set("dialog-error", message(e));
  } finally { submit.disabled = false; }
};

function readableTime(value) {
  return new Date(value * 1000).toLocaleString("zh-CN", {month:"2-digit", day:"2-digit", hour:"2-digit",
    minute:"2-digit", second:"2-digit", hour12:false});
}

get("show-logs").onclick = async () => {
  const client = session;
  const engine = selected;
  displaySheet("history", labels[selected] + " · 操作记录");
  set("logs", "读取中…");
  try {
    const history = await api(engine + "/logs", client);
    if (client !== session || selected !== engine) return;
    const events = history.reverse().map(record => {
      const row = el("li", "", "row");
      const status = el("span", {done:"完成", running:"开始", failed:"失败"}[record.state]);
      status.dataset.tone = {done:"ok", running:"", failed:"error"}[record.state];
      row.append(el("time", readableTime(record.updated_at)), el("span", actions[record.action]), status);
      if (record.state === "failed") row.append(el("small", fix(record)));
      return row;
    });
    get("logs").replaceChildren(...events);
    if (!events.length) set("logs", "本次管理服务启动后暂无操作。");
  } catch (e) {
    if (client === session) set("logs", message(e));
  }
};

function confirm(action) {
  displaySheet("confirmation", actions[action] + " " + labels[selected] + "？");
  set("consequences", maintenance[action]);
  get("apply").onclick = () => {
    sheet.close();
    void perform("actions/" + action);
  };
  get("cancel").focus();
}

get("show-maintenance").onclick = () => {
  const info = active();
  const items = [];
  set("revision-details", (info.pending_gateway_update ? "网关有更新。" : "") +
    (info.previous_revision ? "可回滚版本 " + info.previous_revision.slice(0, 12) : "目前没有可回滚的上一版。"));
  for (const [id, hint] of Object.entries(maintenance)) {
    if (id === "start") continue;  // Shown on the main stage while offline.
    if (["stop", "restart", "reload", "rollback"].includes(id) && !info.gateway_online) continue;
    if (id === "bootstrap" && info.gateway_online) continue;
    if (["restart", "reload", "upgrade"].includes(id) && !info.active_slot) continue;
    if (id === "rollback" && !info.previous_revision) continue;
    const row = el("div");
    const command = button(actions[id], () => confirm(id));
    command.dataset.operation = id;
    command.disabled = busy(selected) || (id === "prepare" && info.resident);
    row.append(command, el("small", command.disabled && id === "prepare" ? "请等模型释放显存后再操作。" : hint));
    items.push(row);
  }
  get("commands").replaceChildren(...items);
  displaySheet("maintenance", labels[selected] + " · 服务管理");
};

async function perform(path, data = {}) {
  const client = session;
  const engine = selected;
  if (busy(engine)) return;
  const current = () => session === client && engine === selected;
  // Ignore responses to polls that started before this mutation.
  updateId++;
  client.pending.add(engine);
  client.engines[engine].job = {
    action: path === "preview" ? "probe" : path === "reference" ? "set-reference" : path.split("/").at(-1),
    state: "running", updated_at: Date.now() / 1000,
  };
  error = "";
  render();
  try {
    const preview = path === "preview";
    if (preview) clearPreview();
    const body = typeof data === "function" ? await data() : data;
    if (!current()) return;
    const result = await api(engine + "/" + path, client, body, preview);
    if (session !== client) return;
    if (!preview) {
      client.engines[engine].job = result;
      if (path === "reference" && current()) {
        editing = false;
        clearPreview();
        get("reference-form").reset();
        set("audio-name", "选择 WAV 或拖到这里");
      }
    } else if (current()) {
      await showPreview(result, engine, current);
      client.engines[engine].job = null;
    }
  } catch (e) {
    if (current()) error = message(e);
  } finally {
    client.pending.delete(engine);
    if (client === session) {
      render();
      void refresh(true);
    }
  }
}

for (const control of document.querySelectorAll("[data-action]")) {
  control.onclick = () => {
    const action = control.dataset.action;
    if (action === "install") {
      void perform("install", {gpu:get("gpu-choices").querySelector(":checked")?.value || "auto"});
    } else void perform("actions/" + action);
  };
}

get("edit-reference").onclick = () => { editing = true; clearPreview(); render(); };
get("close-reference").onclick = () => { resetForms(); render(); };
get("audio").onchange = () => set("audio-name", get("audio").files[0]?.name || "选择 WAV 或拖到这里");

get("reference-form").onsubmit = event => {
  event.preventDefault();
  const file = get("audio").files[0];
  const input = new FormData(event.currentTarget);
  const prompt = get("prompt").value.trim();
  if (!file || file.size > 10 * 1024 * 1024) {
    error = "请使用不超过 10 MiB 的 WAV 文件。";
    render();
    return;
  }
  void perform("reference", () => new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve({audio:String(reader.result).split(",")[1], prompt,
      language:input.get("reference-language")});
    reader.onerror = () => reject(new Error("无法读取音频文件。"));
    reader.readAsDataURL(file);
  }));
};
get("preview-form").onsubmit = event => {
  event.preventDefault();
  const input = new FormData(event.currentTarget);
  const script = get("preview-text");
  const preview = {language:input.get("preview-language")};
  if (script.value !== script.defaultValue) preview.text = script.value.trim();
  void perform("preview", preview);
};

async function copy(value) {
  if (!navigator.clipboard?.writeText) return false;
  try { await navigator.clipboard.writeText(value); return true; }
  catch { return false; }
}
get("copy-address").onclick = async () => {
  const engine = selected;
  const client = session;
  const ok = await copy(get("service-address").textContent);
  if (client !== session || engine !== selected) return;
  if (!ok) window.getSelection()?.selectAllChildren(get("service-address"));
  set("key-feedback", ok ? "地址已复制。" : "地址已选中，请手动复制。");
};
async function accessKey(reveal) {
  if (reveal && !get("key-value").hidden) return clearKey();
  const engine = selected;
  const client = session;
  clearKey();
  const request = ++keyGeneration;
  const valid = () => client === session && selected === engine && !document.hidden && request === keyGeneration;
  try {
    const result = await api(engine + "/api-key", client, {});
    if (!valid()) return;
    const copied = !reveal && await copy(result.key);
    if (!valid()) return;
    if (!copied) {
      const field = get("key-value");
      field.value = result.key;
      field.hidden = false;
      field.focus();
      field.select();
      set("show-key", "隐藏密钥");
    }
    set("key-feedback", copied ? "API 密钥已复制。" : "请手动复制。15 秒后自动隐藏。");
  } catch (e) {
    if (valid()) set("key-feedback", message(e));
  } finally {
    if (valid()) keyTimer = setTimeout(clearKey, 15000);
  }
}
get("copy-key").onclick = () => accessKey(false);
get("show-key").onclick = () => accessKey(true);
