"use strict";

// Màu khung theo phương pháp; mục kết hợp theo việc SIFT + màu đã xác nhận hay chưa
const BOX_COLOR = { sift: "#f59e0b", yolo: "#60a5fa", ok: "#10b981", wait: "#f59e0b" };
const METHODS = {
  sift: { url: "/api/sift", el: document.getElementById("m-sift"), name: "SIFT + màu" },
  yolo: { url: "/api/yolo", el: document.getElementById("m-yolo"), name: "YOLO11n" },
};
const $ = (id) => document.getElementById(id);
const vnd = (v) => Number(v).toLocaleString("vi-VN") + " đ";
const fmtMs = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${ms} ms`);
// Mục "Kết hợp YOLO + SIFT": tách khỏi hai thẻ so sánh, dùng API riêng
const HYBRID_EL = document.getElementById("m-hybrid");
const elOf = (key) => (key === "hybrid" ? HYBRID_EL : METHODS[key].el);

const state = {
  view: "compare",                               // mục đang mở: "compare" (SIFT + màu và YOLO) hoặc "hybrid"
  last: { sift: null, yolo: null, hybrid: null },  // kết quả gần nhất của mỗi phương pháp
  busy: { sift: false, yolo: false, hybrid: false },
  stream: null,
  live: null,                                    // nguồn đang nhận diện liên tục: null, "camera" hoặc "video"
  loops: new Set(),                              // các vòng nhận diện liên tục đang chạy
  sourceLabel: "",
  input: null,                                   // ảnh gần nhất {blob, bitmap, label, id}: chạy lại khi đổi mục
  done: { compare: 0, hybrid: 0 },               // id ảnh mà mỗi mục đã nhận diện
  seq: 0,
};
// Các phương pháp thuộc mục đang mở
const activeKeys = () => (state.view === "hybrid" ? ["hybrid"] : Object.keys(METHODS));
const anyBusy = () => activeKeys().some((k) => state.busy[k]);

/* ------------------------------------------------------------------ Thông tin máy chủ */
async function loadInfo() {
  try {
    const info = await (await fetch("/api/info")).json();
    $("pill-sift").classList.add("ok");
    $("pill-sift").title = `${info.sift_templates} ảnh mẫu SIFT` + (info.color_model ? " + mô hình màu" : "");
    $("pill-yolo").classList.add(info.yolo ? "ok" : "bad");
    $("pill-yolo").title = info.yolo ? `Ngưỡng tin cậy ${info.yolo_conf} · ${info.yolo_classes.length} lớp` : info.yolo_error;
    if (info.samples.length) {
      $("samples").hidden = false;
      for (const name of info.samples) {
        const b = document.createElement("button");
        b.className = "sample";
        b.title = name;
        b.innerHTML = `<img src="/samples/${encodeURIComponent(name)}" alt="Ảnh mẫu ${name}">`;
        b.onclick = async () => {
          const blob = await (await fetch(`/samples/${encodeURIComponent(name)}`)).blob();
          useFile(new File([blob], name, { type: blob.type }));
        };
        $("sample-list").appendChild(b);
      }
    }
  } catch {
    for (const id of ["pill-sift", "pill-yolo"]) $(id).classList.add("bad");
  }
}

/* ------------------------------------------------------------------ Tabs */
const INPUT_TABS = ["camera", "upload", "video"];
function selectTab(which) {
  for (const t of INPUT_TABS) {
    $(`tab-${t}`).setAttribute("aria-selected", String(t === which));
    $(`pane-${t}`).hidden = t !== which;
  }
  if (which !== "camera" && state.live === "camera") setLive(null);
  if (which !== "video") clip.pause();
}
for (const t of INPUT_TABS) $(`tab-${t}`).onclick = () => selectTab(t);
$("input-tabs").addEventListener("keydown", (e) => {
  if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
    const i = INPUT_TABS.findIndex((t) => $(`tab-${t}`).getAttribute("aria-selected") === "true");
    const next = INPUT_TABS[(i + (e.key === "ArrowRight" ? 1 : INPUT_TABS.length - 1)) % INPUT_TABS.length];
    selectTab(next);
    $(`tab-${next}`).focus();
  }
});

/* ------------------------------------------------------------------ Mục: so sánh / kết hợp */
function selectView(view) {
  state.view = view;
  for (const v of ["compare", "hybrid"]) {
    $(`view-tab-${v}`).setAttribute("aria-selected", String(v === view));
    $(`view-${v}`).hidden = v !== view;
  }
  if (state.live) setLive(state.live);  // chuyển các vòng nhận diện liên tục sang mục mới
  else if (state.input && state.done[view] !== state.input.id) rerun();
}
function rerun() {
  const i = state.input;
  if (i && !anyBusy()) recognizeBoth(i.blob, i.bitmap, i.label);
}
$("view-tab-compare").onclick = () => selectView("compare");
$("view-tab-hybrid").onclick = () => selectView("hybrid");
document.querySelector(".view-tabs").addEventListener("keydown", (e) => {
  if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
    const next = state.view === "compare" ? "hybrid" : "compare";
    selectView(next);
    $(`view-tab-${next}`).focus();
  }
});
$("chk-yolo-label").onchange = () => { if (!state.live) rerun(); };

/* ------------------------------------------------------------------ Nhận diện */
// Gửi ảnh tới các phương pháp của mục đang mở. Mục so sánh: cùng một ảnh tới cả hai phương pháp, mỗi kết quả hiện
// ngay khi về (YOLO thường về trước).
function recognizeBoth(blob, bitmap, label) {
  state.sourceLabel = label;
  $("result-source").textContent = label;
  $("result-source").title = label;
  if (state.input?.blob !== blob) state.input = { blob, bitmap, label, id: ++state.seq };
  state.done[state.view] = state.input.id;
  return Promise.all(activeKeys().map((k) => recognize(k, blob, bitmap)));
}

async function recognize(key, blob, bitmap) {
  if (key === "hybrid") return recognizeHybrid(blob, bitmap);
  const m = METHODS[key];
  state.busy[key] = true;
  m.el.dataset.state = "loading";
  if (!state.live) { state.last[key] = null; updateCompare(); }  // không đối chiếu với kết quả của ảnh trước
  if (m.el.querySelector("canvas").width === 0 || !state.live) drawImageOnly(m.el, bitmap);
  const form = new FormData();
  form.append("image", blob, "frame.jpg");
  try {
    const res = await fetch(m.url, { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || `Lỗi máy chủ (${res.status})`);
    state.last[key] = { ...data, bitmap };
    render(key, data, bitmap);
  } catch (err) {
    state.last[key] = null;
    renderError(key, err.message, bitmap);
  } finally {
    state.busy[key] = false;
    if (m.el.dataset.state === "loading") m.el.dataset.state = "done";
    updateCompare();
  }
}

function drawImageOnly(el, bitmap) {
  const c = el.querySelector("canvas");
  c.width = bitmap.width;
  c.height = bitmap.height;
  c.getContext("2d").drawImage(bitmap, 0, 0);
}

// Vẽ ảnh và các khung [{quad, text, color, dashed}] (tọa độ theo ảnh máy chủ nhận: data.width x data.height)
function drawBoxes(el, bitmap, data, items) {
  const c = el.querySelector("canvas");
  c.width = bitmap.width;
  c.height = bitmap.height;
  const g = c.getContext("2d");
  g.drawImage(bitmap, 0, 0);
  const sx = bitmap.width / data.width, sy = bitmap.height / data.height;
  const lw = Math.max(2, Math.round(Math.max(c.width, c.height) / 260));
  const fs = Math.max(13, Math.round(Math.max(c.width, c.height) / 34));
  items.forEach(({ quad, text, color, dashed }) => {
    const pts = quad.map(([x, y]) => [x * sx, y * sy]);
    g.lineWidth = lw;
    g.strokeStyle = color;
    g.fillStyle = color + "22";
    g.setLineDash(dashed ? [lw * 3, lw * 2] : []);
    g.beginPath();
    pts.forEach(([x, y], j) => (j ? g.lineTo(x, y) : g.moveTo(x, y)));
    g.closePath();
    g.fill();
    g.stroke();
    g.setLineDash([]);
    // nhãn: góc trên trái của khung, giữ trong ảnh
    g.font = `600 ${fs}px Inter, "Segoe UI", sans-serif`;
    const tw = g.measureText(text).width + fs * 0.8, th = fs * 1.5;
    let x = Math.min(...pts.map((p) => p[0])), y = Math.min(...pts.map((p) => p[1])) - th;
    x = Math.max(0, Math.min(x, c.width - tw));
    y = Math.max(0, y);
    g.fillStyle = color;
    g.beginPath();
    g.roundRect ? g.roundRect(x, y, tw, th, fs * 0.3) : g.rect(x, y, tw, th);
    g.fill();
    g.fillStyle = "#0b1120";
    g.textBaseline = "middle";
    g.fillText(text, x + fs * 0.4, y + th / 2);
  });
}

function render(key, data, bitmap) {
  const el = METHODS[key].el;
  setDone(el, `${data.notes.length} tờ`);
  drawBoxes(el, bitmap, data, data.notes.map((n) => (
    { quad: n.quad, text: vnd(n.label), color: BOX_COLOR[key] })));
}

function setDone(el, count) {
  el.dataset.state = "done";
  el.querySelector(".error").hidden = true;
  el.querySelector('[data-k="count"]').textContent = count;
}

/* ------------------------------------------------------------------ Bảng từng tờ */
// Hộp bao [x0, y0, x1, y1] của khung, theo tỷ lệ 0–1 của ảnh
function boxOf(n, data) {
  const xs = n.quad.map((p) => p[0] / data.width), ys = n.quad.map((p) => p[1] / data.height);
  const c = (v) => Math.max(0, Math.min(1, v));
  return [c(Math.min(...xs)), c(Math.min(...ys)), c(Math.max(...xs)), c(Math.max(...ys))];
}
function iou(a, b) {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  const area = (r) => (r[2] - r[0]) * (r[3] - r[1]);
  return (w * h) / (area(a) + area(b) - w * h);
}
// Ảnh cắt của tờ tiền, để biết dòng nào ứng với tờ nào trong ảnh
function cropOf(n, data, bitmap) {
  const [x0, y0, x1, y1] = boxOf(n, data);
  const w = Math.max(1, (x1 - x0) * bitmap.width), h = Math.max(1, (y1 - y0) * bitmap.height);
  const k = Math.min(1, 176 / w, 112 / h);
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(w * k));
  c.height = Math.max(1, Math.round(h * k));
  c.getContext("2d").drawImage(bitmap, x0 * bitmap.width, y0 * bitmap.height, w, h, 0, 0, c.width, c.height);
  return c;
}
// Ô bảng: giá trị chính và dòng giải thích bên dưới
function cell(main, sub = "", cls = "") {
  const td = document.createElement("td");
  if (cls) td.className = cls;
  const b = document.createElement("b");
  b.textContent = main;
  td.append(b);
  if (sub) {
    const s = document.createElement("small");
    s.textContent = sub;
    td.append(s);
  }
  return td;
}
function fillTable(id, rows, empty) {
  const body = $(id).tBodies[0];
  $(`${id}-n`).textContent = `${rows.length} tờ`;
  body.replaceChildren(...rows.map(({ crop, cells }) => {
    const tr = document.createElement("tr"), td = document.createElement("td");
    td.append(crop);
    tr.append(td, ...cells);
    return tr;
  }));
  if (!rows.length) {
    const tr = body.insertRow(), td = tr.insertCell();
    tr.className = "empty";
    td.colSpan = 4;
    td.textContent = empty;
  }
}
// Các thanh thời gian dùng chung một thang đo: [[id, ms hoặc null]]
function setTiming(items) {
  const max = Math.max(1, ...items.map(([, ms]) => ms || 0));
  for (const [id, ms] of items) {
    $(`bar-${id}`).style.width = ms == null ? "0" : `${Math.max(1, (ms / max) * 100)}%`;
    $(`ms-${id}`).textContent = ms == null ? "–" : fmtMs(ms);
  }
}

/* ------------------------------------------------------------------ Kết hợp YOLO + SIFT */

async function recognizeHybrid(blob, bitmap) {
  state.busy.hybrid = true;
  HYBRID_EL.dataset.state = "loading";
  if (HYBRID_EL.querySelector("canvas").width === 0 || !state.live) drawImageOnly(HYBRID_EL, bitmap);
  const form = new FormData();
  form.append("image", blob, "frame.jpg");
  try {
    const url = `/api/hybrid?yolo_label=${$("chk-yolo-label").checked ? 1 : 0}`;
    const res = await fetch(url, { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || `Lỗi máy chủ (${res.status})`);
    state.last.hybrid = data;
    renderHybrid(data, bitmap);
  } catch (err) {
    state.last.hybrid = null;
    renderError("hybrid", err.message, bitmap);
  } finally {
    state.busy.hybrid = false;
    if (HYBRID_EL.dataset.state === "loading") HYBRID_EL.dataset.state = "done";
  }
}

function renderHybrid(data, bitmap) {
  const el = HYBRID_EL;
  el.dataset.state = "done";
  // Khung nét đứt: mệnh giá không do SIFT + màu xác nhận (theo YOLO hoặc "?")
  drawBoxes(el, bitmap, data, data.notes.map((n) => ({
    quad: n.quad, text: n.label ? vnd(n.label) + (n.source === "yolo" ? " (YOLO)" : "") : "?",
    color: n.source.startsWith("sift") ? BOX_COLOR.ok : BOX_COLOR.wait,
    dashed: !n.source.startsWith("sift"),
  })));

  const known = data.notes.filter((n) => n.label).length;
  const unsure = data.notes.length - known;
  const disagree = data.notes.filter((n) => n.agree === false).length;
  setDone(el, `${known} tờ` + (unsure ? ` + ${unsure} chưa rõ` : ""));
  setTiming([["h-yolo", data.ms_yolo], ["h-sift", data.ms_sift]]);

  const sum = $("hybrid-summary");
  sum.className = "verdict" + (unsure || disagree ? " diff" : known ? " same" : "");
  sum.textContent = !data.notes.length ? "Không tìm thấy tờ tiền nào"
    : `Nhận được mệnh giá ${known}/${data.notes.length} tờ`;
  const more = [];
  if (data.fallback) more.push("YOLO không thấy tờ nào, kể cả khi xoay ảnh 180°, nên SIFT + màu tìm trên toàn ảnh.");
  if (data.flipped) more.push("YOLO tìm thấy tờ tiền trên ảnh xoay 180°.");
  if (disagree) more.push(`YOLO đoán khác ở ${disagree} tờ, dùng kết quả của SIFT + màu.`);
  if (more.length) sum.append(small(more.join(" ")));

  fillTable("tbl-hybrid", data.notes.map((n) => {
    const bySift = n.source.startsWith("sift");
    const yolo = n.yolo_label ? cell(vnd(n.yolo_label), `độ tin cậy ${n.yolo_conf.toFixed(2)}`, n.agree === false ? "off" : "")
      : cell("Không thấy", "", "none");
    const sift = n.source === "sift" ? cell(vnd(n.label), `${n.inliers ? `${n.inliers} cặp khớp` : "theo màu"}${n.clahe ? ", tăng tương phản" : ""}`)
      : n.source === "sift_full" ? cell(vnd(n.label), n.evidence)
        : cell("Chưa kết luận", n.source === "yolo" ? n.evidence : "", "none");
    const end = !n.label ? cell("Chưa rõ", "Chưa đủ bằng chứng", "diff")
      : cell(vnd(n.label), bySift ? "Đã xác nhận" : "Theo nhãn YOLO", bySift ? "same" : "");
    return { crop: cropOf(n, data, bitmap), cells: [yolo, sift, end] };
  }), "Không tìm thấy tờ tiền nào trong ảnh này");
}

function small(text) {
  const s = document.createElement("small");
  s.textContent = text;
  return s;
}

function renderError(key, msg, bitmap) {
  const el = elOf(key);
  setDone(el, "");
  el.dataset.state = "error";
  if (bitmap) drawImageOnly(el, bitmap);
  const p = el.querySelector(".error");
  p.textContent = `Không nhận diện được: ${msg}`;
  p.hidden = false;
  if (key === "hybrid") {
    $("hybrid-summary").className = "verdict";
    $("hybrid-summary").textContent = "Chưa có kết quả";
    setTiming([["h-yolo", null], ["h-sift", null]]);
    fillTable("tbl-hybrid", [], "Chưa có kết quả cho ảnh này");
  }
}

// Ghép tờ của hai phương pháp: cùng khung hình thì theo vị trí (IoU), khác khung hình (đang nhận diện liên tục) thì
// theo mệnh giá vì tờ tiền có thể đã di chuyển
function pairNotes(a, b) {
  const cand = [];
  a.notes.forEach((x, i) => b.notes.forEach((y, k) => {
    const s = a.bitmap === b.bitmap ? iou(boxOf(x, a), boxOf(y, b)) : Number(x.label === y.label);
    if (s >= 0.3) cand.push([s, i, k]);
  }));
  cand.sort((p, q) => q[0] - p[0]);
  const ua = new Set(), ub = new Set(), pairs = [];
  for (const [, i, k] of cand) {
    if (ua.has(i) || ub.has(k)) continue;
    ua.add(i);
    ub.add(k);
    pairs.push([a.notes[i], b.notes[k]]);
  }
  a.notes.forEach((x, i) => ua.has(i) || pairs.push([x, null]));
  b.notes.forEach((y, k) => ub.has(k) || pairs.push([null, y]));
  return pairs;
}

function updateCompare() {
  const a = state.last.sift, b = state.last.yolo;
  setTiming([["sift", a?.ms], ["yolo", b?.ms]]);
  const v = $("cmp-verdict");
  v.className = "verdict";
  if (!a || !b) {
    const busy = state.busy.sift || state.busy.yolo;
    v.textContent = busy ? "Đang nhận diện…" : "Chưa đủ kết quả để so sánh";
    fillTable("tbl-compare", [], busy ? "Chờ đủ kết quả của hai phương pháp để đối chiếu" : "Chưa có kết quả cho ảnh này");
    return;
  }
  const pairs = pairNotes(a, b);
  const same = pairs.filter(([x, y]) => x && y && x.label === y.label).length;
  if (!pairs.length) v.textContent = "Cả hai không tìm thấy tờ tiền nào";
  else {
    v.classList.add(same === pairs.length ? "same" : "diff");
    v.textContent = same === pairs.length ? `Hai phương pháp khớp cả ${same} tờ` : `Hai phương pháp khớp ${same}/${pairs.length} tờ`;
  }
  const fast = a.ms > b.ms ? ["YOLO11n", a.ms / Math.max(b.ms, 1)] : ["SIFT + màu", b.ms / Math.max(a.ms, 1)];
  v.append(small(`${fast[0]} nhanh hơn ${fast[1].toFixed(1).replace(".", ",")} lần`));

  const one = (n, off) => (n ? cell(vnd(n.label), n.evidence.replace("cặp điểm khớp", "cặp khớp"), off ? "off" : "") : cell("Không thấy", "", "none"));
  fillTable("tbl-compare", pairs.map(([x, y]) => {
    const ok = x && y && x.label === y.label;
    return {
      crop: x && !y ? cropOf(x, a, a.bitmap) : cropOf(y, b, b.bitmap),
      cells: [one(x, y && !ok), one(y, x && !ok),
        ok ? cell("Khớp", "", "same") : cell(x && y ? "Khác mệnh giá" : `Chỉ ${x ? "SIFT" : "YOLO"} thấy`, "", "diff")],
    };
  }), "Không tìm thấy tờ tiền nào trong ảnh này");
}

/* ------------------------------------------------------------------ Tải ảnh lên */
const dz = $("dropzone");
$("file").addEventListener("change", (e) => e.target.files[0] && useFile(e.target.files[0]));
$("btn-pick").onclick = () => $("file").click();
dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); } });
// Kéo thả tệp có kiểu bắt đầu bằng `type` vào phần tử el
function bindDrop(el, type, use) {
  for (const ev of ["dragenter", "dragover"]) el.addEventListener(ev, (e) => { e.preventDefault(); el.classList.add("drag"); });
  for (const ev of ["dragleave", "drop"]) el.addEventListener(ev, (e) => { e.preventDefault(); el.classList.remove("drag"); });
  el.addEventListener("drop", (e) => {
    const f = [...e.dataTransfer.files].find((x) => x.type.startsWith(type));
    if (f) use(f);
  });
}
bindDrop(dz, "image/", useFile);
window.addEventListener("paste", (e) => {
  const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
  if (f) { selectTab("upload"); useFile(f); }
});

let currentFile = null;
async function useFile(file) {
  if (!file.type.startsWith("image/")) return;
  currentFile = file;
  $("preview").src = URL.createObjectURL(file);
  $("preview").hidden = false;
  $("dz-empty").hidden = true;
  $("file-name").textContent = file.name;
  $("btn-run").disabled = false;
  await runFile();
}
$("btn-run").onclick = runFile;
// Chạy thử: nhận diện một ảnh mẫu có nhiều tờ
$("btn-demo").onclick = () => {
  const s = document.querySelector('.sample[title^="nhieu_to"]') || document.querySelector(".sample");
  if (!s) return;
  selectTab("upload");
  s.click();
};

async function runFile() {
  if (!currentFile || anyBusy()) return;
  let bitmap;
  try {
    bitmap = await createImageBitmap(currentFile, { imageOrientation: "from-image" });
  } catch {
    for (const k of activeKeys()) {
      state.last[k] = null;
      renderError(k, "trình duyệt không đọc được ảnh này", null);
    }
    updateCompare();
    return;
  }
  // Gửi đúng ảnh đã xoay theo EXIF để máy chủ và trình duyệt cùng hệ tọa độ
  const blob = await toJpeg(bitmap, 0.92);
  $("btn-run").disabled = true;
  await recognizeBoth(blob, bitmap, `Ảnh tải lên: ${currentFile.name}`);
  $("btn-run").disabled = false;
}

// Thu ảnh về cạnh dài tối đa MAX_SEND_SIDE trước khi gửi: máy chủ chỉ dùng tới 800 px (SIFT) / 640 px (YOLO), và
// Vercel từ chối thân yêu cầu lớn hơn 4,5 MB. Khung trả về được vẽ lại theo tỷ lệ data.width / bitmap.width.
const MAX_SEND_SIDE = 1600;
function toJpeg(source, quality = 0.85) {
  const k = Math.min(1, MAX_SEND_SIDE / Math.max(source.width, source.height));
  const c = document.createElement("canvas");
  c.width = Math.round(source.width * k);
  c.height = Math.round(source.height * k);
  c.getContext("2d").drawImage(source, 0, 0, c.width, c.height);
  return new Promise((r) => c.toBlob(r, "image/jpeg", quality));
}

/* ------------------------------------------------------------------ Video */
// Video được phát ngay trong trình duyệt, không tải lên máy chủ: đang phát thì nhận diện liên tục trên khung hình mới
// nhất (như camera); tạm dừng, tua hoặc hết video thì nhận diện đúng khung hình đang đứng.
const clip = $("clip");
const vdz = $("video-dropzone");
let clipName = "", clipUrl = "", clipPending = false;
const fmtTime = (s) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;

$("video-file").addEventListener("change", (e) => {
  if (e.target.files[0]) useVideo(e.target.files[0]);
  e.target.value = "";  // chọn lại đúng tệp cũ vẫn có tác dụng
});
$("btn-pick-video").onclick = () => $("video-file").click();
vdz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("video-file").click(); } });
bindDrop(vdz, "video/", useVideo);
bindDrop($("clip-stage"), "video/", useVideo);

function useVideo(file) {
  setLive(null);
  if (clipUrl) URL.revokeObjectURL(clipUrl);
  clipUrl = URL.createObjectURL(file);
  clipName = file.name;
  $("video-name").textContent = file.name;
  $("video-hint").textContent = VIDEO_HINT;
  vdz.hidden = true;
  $("clip-stage").hidden = false;
  clip.src = clipUrl;
  clip.play().catch(() => {});  // không tự phát được thì người dùng bấm nút phát; tệp hỏng: xem clip.onerror
}
const VIDEO_HINT = $("video-hint").textContent;

clip.addEventListener("error", () => {
  setLive(null);
  $("clip-stage").hidden = true;
  vdz.hidden = false;
  $("video-hint").textContent = `Trình duyệt không đọc được "${clipName}". Hãy dùng MP4 (H.264) hoặc WebM.`;
});
clip.addEventListener("playing", () => setLive("video"));
clip.addEventListener("pause", () => {
  if (state.live === "video") setLive(null);
  recognizeClipFrame();
});
clip.addEventListener("seeked", recognizeClipFrame);

// Khung hình đang đứng: chờ lần nhận diện trước xong; tua nhiều lần liên tiếp chỉ nhận diện vị trí cuối
async function recognizeClipFrame() {
  if (clipPending) return;
  clipPending = true;
  try {
    while (anyBusy() || clip.seeking) await sleep(50);
    if (!clip.paused || clip.error || $("pane-video").hidden) return;
    const at = clip.currentTime;
    const f = await grabFrame(clip);
    if (f && clip.paused) recognizeBoth(f.blob, f.bitmap, `Video: ${clipName} · ${fmtTime(at)}`);
  } finally {
    clipPending = false;
  }
}

/* ------------------------------------------------------------------ Camera */
const video = $("video");

async function startCamera(deviceId) {
  stopCamera();
  if (!navigator.mediaDevices?.getUserMedia) {
    $("cam-hint").textContent = "Trình duyệt không hỗ trợ camera (cần mở trang qua http://localhost hoặc https).";
    return;
  }
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: deviceId ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
        : { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "environment" },
      audio: false,
    });
  } catch (err) {
    $("cam-hint").textContent = "Không mở được camera: " + (err.name === "NotAllowedError" ? "chưa được cấp quyền." : err.message);
    return;
  }
  video.srcObject = state.stream;
  await video.play();
  $("cam-stage").classList.add("on");
  $("btn-snap").disabled = false;
  $("btn-cam-stop").hidden = false;
  $("cam-hint").textContent = "Đặt tờ tiền vào khung rồi bấm \"Chụp & nhận diện\", hoặc bật nhận diện liên tục.";
  await listCameras();
}

function stopCamera() {
  if (state.live === "camera") setLive(null);
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  state.stream = null;
  video.srcObject = null;
  $("cam-stage").classList.remove("on");
  $("btn-snap").disabled = true;
  $("btn-cam-stop").hidden = true;
}

async function listCameras() {
  const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  const sel = $("sel-camera");
  sel.hidden = cams.length < 2;
  const active = state.stream?.getVideoTracks()[0]?.getSettings().deviceId;
  sel.innerHTML = cams.map((c, i) => `<option value="${c.deviceId}" ${c.deviceId === active ? "selected" : ""}>${c.label || "Camera " + (i + 1)}</option>`).join("");
}
$("sel-camera").onchange = (e) => startCamera(e.target.value);
$("btn-cam-start").onclick = () => startCamera();
$("btn-cam-stop").onclick = stopCamera;

// Khung hình hiện tại của camera hoặc video (camera: cả khung, hoặc chỉ vùng trong khung căn chỉnh)
async function grabFrame(source) {
  const w = source.videoWidth, h = source.videoHeight;
  if (!w || !h) return null;
  let sx = 0, sy = 0, sw = w, sh = h;
  if (source === video && $("chk-roi").checked) {
    // Khung căn chỉnh: rộng 72% vùng hiển thị, tỷ lệ 2,25 : 1, ở giữa (xem .guide trong style.css), nới thêm 8%
    const stage = $("cam-stage").getBoundingClientRect();
    const scale = Math.min(stage.width / w, stage.height / h);
    const gw = (stage.width * 0.72) / scale * 1.08;
    const gh = (stage.width * 0.72 / 2.25) / scale * 1.08;
    sw = Math.min(w, gw); sh = Math.min(h, gh);
    sx = (w - sw) / 2; sy = (h - sh) / 2;
  }
  const c = document.createElement("canvas");
  const k = Math.min(1, MAX_SEND_SIDE / Math.max(sw, sh));  // video điện thoại có thể tới 4K
  c.width = Math.round(sw * k);
  c.height = Math.round(sh * k);
  c.getContext("2d").drawImage(source, sx, sy, sw, sh, 0, 0, c.width, c.height);
  const bitmap = await createImageBitmap(c);
  const blob = await new Promise((r) => c.toBlob(r, "image/jpeg", 0.9));
  return { blob, bitmap };
}

$("btn-snap").onclick = async () => {
  if (anyBusy()) return;
  const f = await grabFrame(video);
  if (f) recognizeBoth(f.blob, f.bitmap, "Ảnh chụp từ camera");
};

// Nhận diện liên tục: mỗi phương pháp của mục đang mở lấy khung hình mới nhất ngay khi xong lần trước, nên YOLO
// (nhanh) cập nhật nhiều lần trong lúc SIFT (chậm) xử lý một khung – thấy rõ chênh lệch tốc độ.
// source: "camera", "video" hoặc null (dừng)
function setLive(source) {
  state.live = source === "camera" && !state.stream ? null : source;
  const cam = state.live === "camera";
  $("chk-live").checked = cam;
  $("live-badge").hidden = !cam;
  $("btn-snap").disabled = !state.stream || cam;
  if (state.live) {
    $("result-source").textContent = cam ? "Camera · nhận diện liên tục" : `Video: ${clipName} · đang phát`;
    for (const k of activeKeys()) liveLoop(k);
  }
}
$("chk-live").onchange = (e) => setLive(e.target.checked ? "camera" : null);

async function liveLoop(key) {
  if (state.loops.has(key)) return;  // vòng của phương pháp này vẫn đang chạy (đổi mục qua lại nhanh)
  state.loops.add(key);
  try {
    // Dừng khi tắt nhận diện liên tục hoặc chuyển sang mục không có phương pháp này
    while (state.live && activeKeys().includes(key)) {
      if (state.busy[key]) { await sleep(50); continue; }
      const f = await grabFrame(state.live === "video" ? clip : video);
      if (!f) { await sleep(100); continue; }
      await recognize(key, f.blob, f.bitmap);
      await sleep(key === "yolo" ? 60 : 150);  // nhường máy chủ / trình duyệt
    }
  } finally {
    state.loops.delete(key);
  }
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

document.addEventListener("visibilitychange", () => { if (document.hidden) { setLive(null); clip.pause(); } });

loadInfo();
