const ui = Object.fromEntries([...document.querySelectorAll("[id]")].map(node => [node.id, node]));
const state = {bucket: "review", queue: {review: [], clean: []}, index: 0, frame: null, dirty: false, busy: false, draw: null};
const query = new URLSearchParams(location.search);
const spot = Math.min(100, Math.max(0, Number(query.get("spot")) || 0));
const spotStats = {ok: 0, reopened: 0, total: 0};
if (query.has("embedded")) document.body.classList.add("embedded");
if (spot) {
    document.body.classList.add("spot");
    state.bucket = "clean";
    ui.add.hidden = true;
    const footer = ui.finish.parentElement;
    const good = document.createElement("button");
    good.textContent = "Всё корректно";
    good.id = "spot-ok";
    const reopen = document.createElement("button");
    reopen.textContent = "Вернуть на проверку";
    reopen.id = "spot-reopen";
    footer.append(good, reopen);
    ui.spotOk = good;
    ui.spotReopen = reopen;
    good.onclick = () => spotDecision(false);
    reopen.onclick = () => spotDecision(true);
}
let maskSignature = "";
let classOptions = [];
const ns = "http://www.w3.org/2000/svg";
const encode = encodeURIComponent;
const projectPath = () => "/api/review/projects/" + encode(ui.projects.value);
const frames = () => state.queue[state.bucket];
const framePath = () => projectPath() + "/" + state.bucket + "/" + encode(frames()[state.index]);
const feedback = (message = "", error = false) => {
    ui.status.textContent = message;
    ui.status.dataset.error = String(error);
};

async function api(url, options) {
    const response = await fetch(url, {cache: "no-store", ...options});
    const body = await response.json();
    if (!response.ok) {
        throw new Error(typeof body.detail === "string" ? body.detail : "Запрос не выполнен");
    }
    return body;
}

function controls() {
    const valid = Boolean(state.frame);
    const editable = valid && state.bucket === "review" && !state.busy;
    ui.projects.disabled = state.busy;
    ui.review.disabled = state.busy;
    ui.clean.disabled = state.busy;
    ui.prev.disabled = state.busy || state.index < 1;
    ui.next.disabled = state.busy || state.index >= frames().length - 1;
    ui.add.disabled = !editable || !ui.image.naturalWidth || !ui["class-picker"].value || Boolean(state.draw);
    ui.save.disabled = !editable || !state.dirty;
    const drawing = state.draw;
    ui["edit-clean"].hidden = state.bucket !== "clean" || Boolean(spot);
    ui["edit-clean"].disabled = !valid || state.busy;
    ui["class-picker"].disabled = !editable || Boolean(drawing);
    ui["add-polygon"].disabled = ui.add.disabled;
    ui["close-polygon"].hidden = drawing?.tool !== "polygon";
    ui["close-polygon"].disabled = (drawing?.points.length || 0) < 3;
    ui["undo-point"].hidden = drawing?.tool !== "polygon";
    ui["undo-point"].disabled = !drawing?.points.length;
    ui["cancel-draw"].hidden = !drawing;
    ui.save.disabled ||= Boolean(drawing);
    ui.finish.disabled = !editable || Boolean(drawing) || state.frame.detections.some(det => det.qc_bucket === "needs_review");
    ui.position.textContent = valid ? `${state.index + 1} / ${frames().length}` : "";
    if (spot) {
        ui.spotOk.disabled = !valid || state.busy;
        ui.spotReopen.disabled = !valid || state.busy;
    }
    ui.count.textContent = spot
        ? `${spotStats.ok + spotStats.reopened} / ${spotStats.total} проверено · ${spotStats.reopened} возвращено`
        : `${state.queue.review.length} на проверке · ${state.queue.clean.length} проверено`;
    ui.review.setAttribute("aria-pressed", String(state.bucket === "review"));
    ui.clean.setAttribute("aria-pressed", String(state.bucket === "clean"));
}

async function action(work) {
    if (state.busy) return;
    state.busy = true;
    controls();
    feedback();
    try {
        await work();
    } catch (error) {
        feedback(error.message, true);
    } finally {
        state.busy = false;
        controls();
        renderDetections();
    }
}

function button(text, handler, on = true) {
    const element = document.createElement("button");
    element.textContent = text;
    element.disabled = !on;
    element.addEventListener("click", handler);
    return element;
}

function renderDetections() {
    ui.detections.replaceChildren();
    const editable = !state.busy && state.bucket === "review";
    for (const [index, det] of (state.frame?.detections ?? []).entries()) {
        const row = document.createElement("li");
        const label = document.createElement("strong");
        label.textContent = det.class || "Без класса";
        const detail = document.createElement("small");
        const statuses = {accepted: "Принято", rejected: "Отклонено", needs_review: "На проверке"};
        detail.textContent = statuses[det.qc_bucket || "accepted"] + (det.qc_reason ? " · " + det.qc_reason : "");
        const actions = document.createElement("div");
        actions.className = "actions";
        const update = status => { det.qc_bucket = status; det.edited = true; changed(); };
        actions.append(
            button("Принять", () => update("accepted"), editable && det.qc_bucket !== "accepted"),
            button("Отклонить", () => {
                if (det.index === null) state.frame.detections.splice(index, 1);
                else update("rejected");
                changed();
            }, editable && det.qc_bucket !== "rejected"),
            button("Рамка", () => startDraw(index, "bbox"), editable && Boolean(ui.image.naturalWidth) && !state.draw),
            button("Контур", () => startDraw(index, "polygon"), editable && Boolean(ui.image.naturalWidth) && !state.draw),
            button("Применить выбранный класс", () => {
                det.class = ui["class-picker"].value; det.edited = true; changed();
            }, editable && Boolean(ui["class-picker"].value) && !state.draw),
        );
        row.append(label, detail);
        if (state.bucket === "review") row.append(actions);
        ui.detections.append(row);
    }
}

function paint() {
    ui.overlay.replaceChildren();
    const drawing = state.draw;
    ui.overlay.dataset.draw = String(Boolean(drawing));
    if (!ui.image.naturalWidth || !state.frame) return;
    ui.overlay.setAttribute("viewBox", `0 0 ${ui.image.naturalWidth} ${ui.image.naturalHeight}`);
    const rectangle = (box, color) => {
        if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite)) return;
        const [x1, y1, x2, y2] = box;
        const rect = document.createElementNS(ns, "rect");
        for (const [key, val] of Object.entries({x: x1, y: y1, width: x2 - x1, height: y2 - y1, stroke: color})) rect.setAttribute(key, val);
        ui.overlay.append(rect);
    };
    const shape = (kind, points) => {
        const node = document.createElementNS(ns, kind);
        node.setAttribute("points", points.map(point => point.join(",")).join(" "));
        ui.overlay.append(node);
    };
    const displayed = state.frame.detections.filter(det => det.qc_bucket !== "rejected");
    for (const det of displayed) {
        if (ui.boxes.checked && !det.polygon) rectangle(det.bbox, det.qc_bucket === "needs_review" ? "#ffbf5d" : "#6ce9b7");
        if ((ui.boxes.checked || ui.masks.checked) && det.polygon) shape("polygon", det.polygon);
    }
    const masks = displayed.filter(det => ui.masks.checked && det.has_mask);
    const signature = [framePath(), state.frame.revision, ...masks.map(det => det.index)].join("|");
    if (signature !== maskSignature) {
        maskSignature = signature;
        ui["mask-layer"].replaceChildren();
        for (const det of masks) {
            const mask = document.createElement("img");
            mask.alt = "";
            mask.src = framePath() + "/mask/" + det.index;
            ui["mask-layer"].append(mask);
        }
    }
    if (drawing?.box) rectangle(drawing.box, "#ffffff");
    if (drawing?.points.length) {
        shape("polyline", drawing.points);
        for (const [x, y] of drawing.points) {
            const point = document.createElementNS(ns, "circle");
            point.setAttribute("cx", x);
            point.setAttribute("cy", y);
            point.setAttribute("r", Math.max(3, ui.image.naturalWidth / 280));
            ui.overlay.append(point);
        }
    }
}

function changed() {
    state.dirty = true;
    renderDetections();
    controls();
    paint();
}

function startDraw(index, tool) {
    if (!state.frame || !ui.image.naturalWidth || state.busy) return;
    const label = index === null ? ui["class-picker"].value : state.frame.detections[index].class;
    if (!label || state.draw) return;
    state.draw = {index, label, tool, points: []};
    ui["draw-hint"].textContent = tool === "polygon"
        ? "Кликайте по границе объекта, затем нажмите «Замкнуть контур»."
        : "Протяните рамку мышью от одного угла до другого.";
    controls();
    renderDetections();
    paint();
}

function applyGeometry(box, polygon = null) {
    const {index, label, tool} = state.draw;
    stopDraw();
    if (box[2] - box[0] < 2 || box[3] - box[1] < 2) return;
    const edit = {bbox: box, polygon, geometry: tool, has_mask: false, edited: true};
    if (index === null) state.frame.detections.push({index, class: label, qc_bucket: "accepted", ...edit});
    else Object.assign(state.frame.detections[index], edit);
    changed();
}

ui["close-polygon"].onclick = () => {
    const points = state.draw?.points;
    if (!points || points.length < 3) return;
    const xs = points.map(point => point[0]);
    const ys = points.map(point => point[1]);
    applyGeometry([Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)], points);
};
ui["undo-point"].onclick = () => { state.draw?.points.pop(); controls(); paint(); };
ui["cancel-draw"].onclick = stopDraw;

function stopDraw() {
    state.draw = null;
    ui["draw-hint"].textContent = "";
    controls();
    renderDetections();
    paint();
}

function coordinates(event) {
    const rect = ui.overlay.getBoundingClientRect();
    const clamp = value => Math.max(0, Math.min(1, value));
    return [
        Math.round(clamp((event.clientX - rect.left) / rect.width) * ui.image.naturalWidth),
        Math.round(clamp((event.clientY - rect.top) / rect.height) * ui.image.naturalHeight),
    ];
}

ui.overlay.addEventListener("pointerdown", event => {
    if (!state.draw || event.button !== 0) return;
    const point = coordinates(event);
    if (state.draw.tool === "polygon") {
        const points = state.draw.points;
        if (points.length < 128 && !points.some(([x, y]) => x === point[0] && y === point[1])) points.push(point);
        controls();
        paint();
        return;
    }
    state.draw.start = point;
    ui.overlay.setPointerCapture(event.pointerId);
});
function track(event) {
    if (!state.draw?.start) return;
    const [x, y] = coordinates(event);
    const [sx, sy] = state.draw.start;
    state.draw.box = [Math.min(sx, x), Math.min(sy, y), Math.max(sx, x), Math.max(sy, y)];
    paint();
}
ui.overlay.addEventListener("pointermove", track);
ui.overlay.addEventListener("pointercancel", stopDraw);
ui.overlay.addEventListener("pointerup", event => {
    if (!state.draw?.start) return;
    track(event);
    applyGeometry(state.draw.box);
});

async function loadFrame() {
    stopDraw();
    state.frame = null;
    state.dirty = false;
    ui["image-stage"].hidden = true;
    ui.image.removeAttribute("src");
    ui["mask-layer"].replaceChildren();
    maskSignature = "";
    ui.empty.hidden = false;
    ui.empty.textContent = frames().length ? "Загрузка кадра…" : "В этой очереди пока нет кадров";
    renderDetections();
    if (!frames().length) return;
    const frame = await api(framePath());
    frame.detections.forEach((det, index) => { det.index = index; });
    state.frame = frame;
    if (frame.warning) feedback(frame.warning, true);
    ui.image.src = framePath() + "/image";
}
ui.image.addEventListener("load", () => {
    ui.empty.hidden = true;
    ui["image-stage"].hidden = false;
    controls();
    renderDetections();
    paint();
});
ui.image.addEventListener("error", () => {
    ui.empty.textContent = "Исходный кадр не найден";
    ui.empty.hidden = false;
    ui["image-stage"].hidden = true;
    controls();
});
async function loadQueue() {
    state.frame = null;
    state.dirty = false;
    state.queue = {review: [], clean: []};
    ui["image-stage"].hidden = true;
    ui.empty.hidden = false;
    ui.empty.textContent = "Загрузка очереди…";
    renderDetections();
    state.queue = await api(projectPath());
    if (!spot) {
        const configs = await api("/api/workspace/classes?project=" + encode(ui.projects.value));
        classOptions = configs.find(config => !config.error)?.classes || [];
        ui["class-picker"].replaceChildren(...classOptions.map(label => new Option(label, label)));
    }
    if (spot) {
        for (let index = state.queue.clean.length - 1; index > 0; index--) {
            const random = Math.floor(Math.random() * (index + 1));
            [state.queue.clean[index], state.queue.clean[random]] = [state.queue.clean[random], state.queue.clean[index]];
        }
        state.queue.clean = state.queue.clean.slice(0, Math.ceil(state.queue.clean.length * spot / 100));
        spotStats.total = state.queue.clean.length;
        spotStats.ok = 0;
        spotStats.reopened = 0;
    }
    state.index = Math.min(state.index, Math.max(0, frames().length - 1));
    await loadFrame();
}

function spotDecision(reopen) {
    if (!state.frame) return;
    action(async () => {
        if (reopen) {
            await api(framePath() + "/reopen", {
                method: "POST", headers: {"Content-Type": "application/json"},
                body: JSON.stringify({revision: state.frame.revision}),
            });
            spotStats.reopened += 1;
        } else spotStats.ok += 1;
        state.queue.clean.splice(state.index, 1);
        state.index = Math.min(state.index, Math.max(0, frames().length - 1));
        await loadFrame();
        if (!frames().length) feedback("Выборочный контроль завершён");
    });
}

ui["edit-clean"].onclick = () => {
    const name = frames()[state.index];
    action(async () => {
        await api(framePath() + "/reopen", {
            method: "POST", headers: {"Content-Type": "application/json"},
            body: JSON.stringify({revision: state.frame.revision, request_recheck: false}),
        });
        state.bucket = "review";
        await loadQueue();
        state.index = Math.max(0, frames().indexOf(name));
        await loadFrame();
    });
};
ui["class-picker"].onchange = () => { controls(); renderDetections(); };

const canLeave = () => !state.dirty || confirm("Уйти без сохранения изменений?");
ui.projects.addEventListener("change", () => {
    if (!canLeave()) { ui.projects.value = state.selectedProject; return; }
    state.selectedProject = ui.projects.value;
    state.index = 0;
    action(loadQueue);
});
for (const bucket of ["review", "clean"]) ui[bucket].onclick = () => {
    if (state.bucket === bucket || !canLeave()) return;
    state.bucket = bucket;
    state.index = 0;
    action(loadFrame);
};
function navigate(offset) {
    const index = state.index + offset;
    if (state.busy || index < 0 || index >= frames().length || !canLeave()) return;
    state.index = index;
    action(loadFrame);
}
ui.prev.onclick = () => navigate(-1);
ui.next.onclick = () => navigate(1);
ui.add.onclick = () => startDraw(null, "bbox");
ui["add-polygon"].onclick = () => startDraw(null, "polygon");
ui.boxes.onchange = ui.masks.onchange = paint;

function save(finish) {
    if (!state.frame || state.bucket !== "review") return;
    const empty = !state.frame.detections.some(det => (det.qc_bucket || "accepted") === "accepted");
    if (finish && empty && !confirm("Завершить кадр без подтверждённых объектов?")) return;
    action(async () => {
        const edits = state.frame.detections.filter(det => det.edited).map(det => ({
            index: det.index, status: det.qc_bucket || "accepted", label: det.class,
            bbox: det.geometry || det.index === null ? det.bbox : null,
            polygon: det.geometry === "polygon" ? det.polygon : null,
            geometry: det.geometry || null,
        }));
        const result = await api(framePath(), {
            method: "PUT", headers: {"Content-Type": "application/json"},
            body: JSON.stringify({revision: state.frame.revision, edits, finish, confirm_empty: finish && empty}),
        });
        state.dirty = false;
        if (finish) await loadQueue();
        else {
            state.frame.revision = result.revision;
            await loadFrame();
        }
        feedback(finish ? "Кадр проверен" : "Изменения сохранены");
    });
}
ui.save.onclick = () => save(false);
ui.finish.onclick = () => save(true);
window.addEventListener("beforeunload", event => {
    if (state.dirty) { event.preventDefault(); event.returnValue = ""; }
});
document.addEventListener("keydown", event => {
    if (event.key === "Escape") stopDraw();
    if (event.target.matches("input, select, textarea, button") || state.busy || state.draw) return;
    if (event.key === "ArrowLeft") navigate(-1);
    if (event.key === "ArrowRight") navigate(1);
    if (!spot && event.key === "Enter" && !ui.finish.disabled) save(true);
});
action(async () => {
    const projects = await api("/api/review/projects");
    for (const project of projects) ui.projects.add(new Option(project, project));
    if (!projects.length) { ui.empty.textContent = "Нет проектов для проверки"; return; }
    state.selectedProject = ui.projects.value;
    await loadQueue();
});
