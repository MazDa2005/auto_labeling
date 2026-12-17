const ui = Object.fromEntries([...document.querySelectorAll("[id]")].map(node => [node.id, node]));
const state = {bucket: "review", queue: {review: [], clean: []}, index: 0, frame: null, all: [], allNames: [], dirty: false, busy: false, draw: null};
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
let classColors = {};
const view = {zoom: 1, x: 0, y: 0, width: 0, height: 0, viewportWidth: 0, viewportHeight: 0, hand: false, pan: null};
const ns = "http://www.w3.org/2000/svg";
const encode = encodeURIComponent;
const projectPath = () => "/api/review/projects/" + encode(ui.projects.value);
let reasonIndex = {};
let reasonFilter = "";
let reasonProject = "";
const frames = () => state.bucket === "all" ? state.allNames
    : state.bucket === "review" && reasonFilter ? (reasonIndex[reasonFilter] ?? []) : state.queue[state.bucket];

async function loadReasons() {
    if (reasonProject !== projectPath()) {
        reasonIndex = await api(projectPath() + "/reasons");
        reasonProject = projectPath();
    }
    renderReasons();
}

function removeReasonFrame(id) {
    for (const [reason, ids] of Object.entries(reasonIndex)) {
        const index = ids.indexOf(id);
        if (index >= 0) ids.splice(index, 1);
        if (!ids.length) delete reasonIndex[reason];
    }
}

async function refreshReasonFrame(id) {
    const updates = await api(projectPath() + "/reasons?frame_id=" + encode(id));
    removeReasonFrame(id);
    for (const reason of Object.keys(updates)) {
        reasonIndex[reason] ??= [];
        reasonIndex[reason].push(id);
        reasonIndex[reason].sort();
    }
}

function renderReasons() {
    ui["reason-filter"].replaceChildren(new Option("Все причины", ""),
        ...Object.entries(reasonIndex).sort((a, b) => b[1].length - a[1].length)
            .map(([reason, ids]) => new Option(`${reason} · ${ids.length}`, reason)));
    if (reasonFilter && !Object.hasOwn(reasonIndex, reasonFilter)) {
        ui["reason-filter"].add(new Option(`${reasonFilter} · 0`, reasonFilter));
    }
    ui["reason-filter"].value = reasonFilter;
}
const current = () => state.bucket === "all"
    ? state.all[state.index]
    : {id: frames()[state.index], bucket: state.bucket};
const activeBucket = () => current()?.bucket;
const framePath = () => projectPath() + "/" + activeBucket() + "/" + encode(current()?.id);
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

function canEditFrame() {
    return Boolean(state.frame) && (activeBucket() === "review" || state.bucket === "all");
}

function controls() {
    const valid = Boolean(state.frame);
    const canZoom = Boolean(view.width) && !ui["image-stage"].hidden;
    ui["zoom-in"].disabled = !canZoom || view.zoom >= 8;
    ui["zoom-out"].disabled = !canZoom || view.zoom <= 1;
    ui["zoom-fit"].disabled = !canZoom;
    ui["pan-tool"].disabled = !canZoom;
    ui["zoom-fit"].textContent = Math.round(view.zoom * 100) + "%";
    ui["pan-tool"].setAttribute("aria-pressed", String(view.hand));
    const editable = canEditFrame() && !state.busy;
    ui["reason-wrap"].hidden = state.bucket !== "review";
    ui["reason-filter"].disabled = state.busy;
    ui.projects.disabled = state.busy;
    ui.review.disabled = state.busy;
    ui.clean.disabled = state.busy;
    ui.prev.disabled = state.busy || state.index < 1;
    ui.next.disabled = state.busy || state.index >= frames().length - 1;
    ui.add.disabled = !editable || !ui.image.naturalWidth || !ui["class-picker"].value || Boolean(state.draw);
    ui.save.disabled = !editable || !state.dirty;
    const drawing = state.draw;
    const bucket = activeBucket();
    ui["edit-clean"].hidden = state.bucket === "all" || !["clean", "raw"].includes(bucket) || Boolean(spot);
    ui["edit-clean"].disabled = !valid || state.busy || !ui.image.naturalWidth;
    ui["edit-clean"].textContent = bucket === "raw" ? "Начать ручную разметку" : "Редактировать проверенный кадр";
    ui["frame-search"].hidden = state.bucket !== "all";
    ui.all.disabled = state.busy;
    ui["class-picker"].disabled = !editable || Boolean(drawing);
    ui["add-polygon"].disabled = ui.add.disabled;
    ui["close-polygon"].hidden = drawing?.tool !== "polygon";
    ui["close-polygon"].disabled = (drawing?.points.length || 0) < 3;
    ui["undo-point"].hidden = drawing?.tool !== "polygon";
    ui["undo-point"].disabled = !drawing?.points.length;
    ui["cancel-draw"].hidden = !drawing;
    ui.save.disabled ||= Boolean(drawing);
    ui.finish.disabled = !editable || Boolean(drawing) || state.frame.detections.some(det => det.qc_bucket === "needs_review");
    const frameName = state.bucket === "all" ? frames()[state.index] : "";
    const stage = {raw: "Без разметки", review: "На проверке", clean: "Проверен"}[bucket];
    ui.position.textContent = valid
        ? `${state.index + 1} / ${frames().length}${frameName ? " · " + frameName + " · " + stage : ""}`
        : "";
    if (spot) {
        ui.spotOk.disabled = !valid || state.busy;
        ui.spotReopen.disabled = !valid || state.busy;
    }
    ui.count.textContent = spot
        ? `${spotStats.ok + spotStats.reopened} / ${spotStats.total} проверено · ${spotStats.reopened} возвращено`
        : `${state.queue.review.length} на проверке · ${state.queue.clean.length} проверено`;
    ui.review.setAttribute("aria-pressed", String(state.bucket === "review"));
    ui.clean.setAttribute("aria-pressed", String(state.bucket === "clean"));
    ui.all.setAttribute("aria-pressed", String(state.bucket === "all"));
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

function colorFor(label) {
    const configured = classColors[label];
    if (typeof configured === "string" && /^#(?:[a-f0-9]{3}|[a-f0-9]{6})$/i.test(configured)) return configured;
    let hash = 0;
    for (const char of String(label || "")) hash = (Math.imul(31, hash) + char.codePointAt(0)) >>> 0;
    return `hsl(${hash % 360} 80% 60%)`;
}

function clearMasks() {
    maskSignature = "";
    ui["mask-layer"].width = 1;
    ui["mask-layer"].height = 1;
    ui["mask-status"].textContent = "";
}

function applyMaskAlpha(pixels, outlineWidth) {
    const {data, width, height} = pixels;
    if (!outlineWidth) {
        for (let index = 0; index < data.length; index += 4) {
            data[index + 3] = data[index] * data[index + 3] / 255;
        }
        return;
    }

    const foreground = new Uint8Array(width * height);
    for (let i = 0; i < foreground.length; i++) {
        foreground[i] = data[i * 4] * data[i * 4 + 3] >= 128 * 255 ? 1 : 0;
    }
    const vertical = outlineWidth * width;
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const i = y * width + x;
            const interior = x >= outlineWidth && x < width - outlineWidth
                && y >= outlineWidth && y < height - outlineWidth
                && foreground[i - outlineWidth] && foreground[i + outlineWidth]
                && foreground[i - vertical] && foreground[i + vertical];
            data[i * 4 + 3] = foreground[i] && !interior ? 255 : 0;
        }
    }
}

async function paintMasks(masks, signature, outlineOnly) {
    const target = ui["mask-layer"];
    const ratio = Math.min(1, 1080 / Math.max(ui.image.naturalWidth, ui.image.naturalHeight));
    target.width = Math.max(1, Math.round(ui.image.naturalWidth * ratio));
    target.height = Math.max(1, Math.round(ui.image.naturalHeight * ratio));
    ui["mask-status"].textContent = "";
    if (!masks.length) return;

    target.style.opacity = outlineOnly ? ".95" : "";
    const outlineWidth = outlineOnly ? Math.max(1, Math.round(3 * target.width / (view.width || target.width))) : 0;
    const targetContext = target.getContext("2d");
    const buffer = document.createElement("canvas");
    buffer.width = target.width;
    buffer.height = target.height;
    const context = buffer.getContext("2d", {willReadFrequently: true});
    let missing = 0;
    for (const {url, color} of masks) {
        if (signature !== maskSignature) return;
        try {
            const image = new Image();
            image.src = url;
            await image.decode();
            if (signature !== maskSignature) return;
            context.clearRect(0, 0, buffer.width, buffer.height);
            context.drawImage(image, 0, 0, buffer.width, buffer.height);
            const pixels = context.getImageData(0, 0, buffer.width, buffer.height);
            applyMaskAlpha(pixels, outlineWidth);
            context.putImageData(pixels, 0, 0);
            context.globalCompositeOperation = "source-in";
            context.fillStyle = color;
            context.fillRect(0, 0, buffer.width, buffer.height);
            context.globalCompositeOperation = "source-over";
            targetContext.drawImage(buffer, 0, 0);
        } catch {
            missing += 1;
        }
    }
    if (missing && signature === maskSignature) ui["mask-status"].textContent = `Не загрузились маски: ${missing}`;
}

function objectLabel(det, index) {
    return `#${index + 1} ${det.class || "Без класса"}`;
}

function boxOverlap(a, b) {
    if (a.bbox?.length !== 4 || b.bbox?.length !== 4) return 0;
    const [x1, y1, x2, y2] = a.bbox;
    const [u1, v1, u2, v2] = b.bbox;
    const intersection = Math.max(0, Math.min(x2, u2) - Math.max(x1, u1))
        * Math.max(0, Math.min(y2, v2) - Math.max(y1, v1));
    const union = (x2 - x1) * (y2 - y1) + (u2 - u1) * (v2 - v1) - intersection;
    return union > 0 ? intersection / union : 0;
}

function renderDetections() {
    ui.detections.replaceChildren();
    const editable = !state.busy && canEditFrame();
    const detections = state.frame?.detections ?? [];
    const gloves = detections.filter(det => det.qc_bucket !== "rejected"
        && ["gloves", "welding_gloves"].includes(det.class));
    const matches = det => gloves.filter(other => other.class !== det.class && boxOverlap(det, other) >= .7);
    for (const [index, det] of detections.entries()) {
        const row = document.createElement("li");
        const label = document.createElement("strong");
        label.className = "class-tag";
        const swatch = document.createElement("span");
        swatch.className = "class-swatch";
        swatch.style.backgroundColor = colorFor(det.class);
        label.append(swatch, document.createTextNode(objectLabel(det, index)));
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
        );
        row.append(label, detail);
        if (canEditFrame()) {
            const classSelect = document.createElement("select");
            const classes = new Set([...ui["class-picker"].options].map(option => option.value));
            classSelect.setAttribute("aria-label", `Сменить класс объекта ${index + 1}`);
            classSelect.title = "Сменить класс объекта";
            classSelect.disabled = !editable || Boolean(state.draw) || !classes.size;
            for (const className of new Set([det.class, ...classes])) {
                classSelect.add(new Option(className, className));
            }
            classSelect.value = det.class;
            classSelect.onchange = () => {
                if (state.busy || state.draw || !classes.has(classSelect.value) || classSelect.value === det.class) return;
                det.class = classSelect.value;
                det.edited = true;
                changed();
                ui.detections.children[index]?.querySelector("select")?.focus({preventScroll: true});
            };
            actions.append(classSelect);
            const overlap = det.qc_reason?.match(/^перекрытие '([^']+)'\/'([^']+)'/);
            let opponents = [];
            if (overlap && det.qc_bucket === "needs_review") {
                const oppositeClass = overlap[1] === det.class ? overlap[2] : overlap[1];
                opponents = detections.filter(other => other.class === oppositeClass
                    && other.qc_bucket !== "rejected" && boxOverlap(det, other) >= .7)
                    .sort((a, b) => boxOverlap(det, b) - boxOverlap(det, a));
            } else if (gloves.includes(det) && det.qc_reason?.startsWith("конфликт")
                && det.qc_reason.includes("welding_gloves")) {
                const candidates = matches(det);
                if (candidates.length === 1 && matches(candidates[0]).length === 1) opponents = candidates;
            }
            if (editable && opponents.length) {
                for (const other of opponents) {
                    const choose = selected => {
                        if (state.busy || state.draw) return;
                        const loser = selected === det ? other : det;
                        if (!selected) {
                            other.qc_bucket = "rejected";
                            other.qc_reason = null;
                            other.edited = true;
                        }
                        loser.qc_bucket = "rejected";
                        loser.qc_reason = null;
                        loser.edited = true;
                        const hasContour = selected && (selected.has_mask || selected.polygon);
                        const reason = selected?.qc_reason || "";
                        const otherClass = loser.class;
                        const sameIssue = (reason.startsWith("перекрытие") || reason.startsWith("конфликт"))
                            && reason.includes("'" + otherClass + "'");
                        const additionalOverlap = selected && detections.some(item => item !== selected && item !== loser
                            && item.class === otherClass && item.qc_bucket !== "rejected"
                            && boxOverlap(selected, item) >= .7);
                        if (hasContour && sameIssue && !additionalOverlap) {
                            selected.qc_bucket = "accepted";
                            selected.qc_reason = null;
                            selected.edited = true;
                        }
                        changed();
                        const accepted = detections.some(item => item.qc_bucket === "accepted");
                        const pending = state.frame.warning || detections.some(item =>
                            item.qc_bucket === "needs_review"
                            || (item.qc_bucket === "rejected" && item.qc_reason
                                && item.qc_reason !== "решение ручной проверки"));
                        save(Boolean(accepted && !pending));
                    };
                    const names = {gloves: "обычные перчатки", welding_gloves: "сварочные перчатки"};
                    actions.append(
                        button("Оставить " + (names[det.class] || det.class), () => choose(det), !state.draw),
                        button("Оставить " + (names[other.class] || other.class)
                            + (opponents.length > 1 ? ` (#${detections.indexOf(other) + 1})` : ""),
                            () => choose(other), !state.draw),
                    );
                    if (!overlap) actions.append(button("Отклонить обе детекции", () => choose(null), !state.draw));
                }
            }
            row.append(actions);
        }
        ui.detections.append(row);
    }
}

function paint() {
    ui.overlay.replaceChildren();
    const drawing = state.draw;
    ui.overlay.dataset.draw = String(Boolean(drawing));
    if (!ui.image.naturalWidth || !state.frame) return;
    ui.overlay.setAttribute("viewBox", `0 0 ${ui.image.naturalWidth} ${ui.image.naturalHeight}`);
    const outlineOnly = ui.masks.checked && !ui.boxes.checked;
    const rectangle = (box, color, pending = false) => {
        if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite)) return;
        const [x1, y1, x2, y2] = box;
        const rect = document.createElementNS(ns, "rect");
        for (const [key, val] of Object.entries({x: x1, y: y1, width: x2 - x1, height: y2 - y1, stroke: color})) rect.setAttribute(key, val);
        if (pending) rect.setAttribute("stroke-dasharray", "4 3");
        ui.overlay.append(rect);
    };
    const shape = (kind, points, color = null) => {
        const node = document.createElementNS(ns, kind);
        node.setAttribute("points", points.map(point => point.join(",")).join(" "));
        if (color) {
            node.setAttribute("stroke", color);
            node.setAttribute("fill", ui.masks.checked && !outlineOnly ? color : "none");
            node.setAttribute("fill-opacity", ".28");
            if (outlineOnly) node.style.strokeWidth = "3px";
        }
        ui.overlay.append(node);
    };
    const displayed = state.frame.detections
        .map((det, index) => ({det, index}))
        .filter(({det}) => det.qc_bucket !== "rejected");
    for (const {det} of displayed) {
        const color = colorFor(det.class);
        if (ui.boxes.checked && !det.polygon) rectangle(det.bbox, color, det.qc_bucket === "needs_review");
        if ((ui.boxes.checked || ui.masks.checked) && det.polygon) shape("polygon", det.polygon, color);
    }
    if (!drawing) paintObjectLabels(displayed);
    const masks = displayed.map(({det}) => det).filter(det => ui.masks.checked && det.has_mask).map(det => ({
        url: framePath() + "/mask/" + det.index, color: colorFor(det.class),
    }));
    const maskFitWidth = outlineOnly ? view.width : 0;
    const signature = JSON.stringify([framePath(), state.frame.revision, masks, outlineOnly, maskFitWidth]);
    if (signature !== maskSignature) {
        maskSignature = signature;
        paintMasks(masks, signature, outlineOnly);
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

function paintObjectLabels(displayed) {
    if (!ui.boxes.checked && !ui.masks.checked) return;
    const width = ui.image.naturalWidth;
    const height = ui.image.naturalHeight;
    const font = 12 * width / ((ui.image.clientWidth || width) * view.zoom);
    const lineHeight = font * 1.25;
    const placed = [];
    for (const {det, index} of displayed) {
        if (!ui.boxes.checked && !det.polygon && !det.has_mask) continue;
        const box = det.bbox;
        if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite)) continue;
        const label = document.createElementNS(ns, "text");
        label.setAttribute("class", "object-label");
        label.setAttribute("fill", colorFor(det.class));
        label.setAttribute("font-size", font);
        label.textContent = objectLabel(det, index);
        ui.overlay.append(label);
        const length = label.getComputedTextLength();
        const x = Math.max(0, Math.min(box[0], width - length));
        const first = Math.max(font, Math.min(box[1] - font / 4, height - font / 4));
        let y = first;
        const overlaps = baseline => placed.some(item =>
            Math.abs(baseline - item.y) < lineHeight && x < item.x + item.length && x + length > item.x
        );
        while (overlaps(y) && y + lineHeight < height) y += lineHeight;
        if (overlaps(y)) {
            y = first;
            while (overlaps(y) && y - lineHeight > font) y -= lineHeight;
        }
        placed.push({x, y, length});
        label.setAttribute("x", x);
        label.setAttribute("y", y);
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
    view.hand = false;
    updateView();
    ui.viewport.focus({preventScroll: true});
    const label = index === null ? ui["class-picker"].value : state.frame.detections[index].class;
    if (!label || state.draw) return;
    state.draw = {index, label, tool, points: []};
    ui["draw-hint"].textContent = tool === "polygon"
        ? "Кликайте по границе объекта. N или «Замкнуть контур» завершит рисование."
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

function closePolygon() {
    if (state.draw?.tool !== "polygon") return;
    const points = state.draw.points;
    if (!points || points.length < 3) return;
    const xs = points.map(point => point[0]);
    const ys = points.map(point => point[1]);
    applyGeometry([Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)], points);
}
ui["close-polygon"].onclick = closePolygon;
ui["undo-point"].onclick = () => { state.draw?.points.pop(); controls(); paint(); };
ui["cancel-draw"].onclick = stopDraw;

function stopDraw() {
    state.draw = null;
    ui["draw-hint"].textContent = "";
    controls();
    renderDetections();
    paint();
}

function constrainView(offset, imageSize, viewportSize) {
    return imageSize <= viewportSize
        ? (viewportSize - imageSize) / 2
        : Math.min(0, Math.max(viewportSize - imageSize, offset));
}

function updateView() {
    view.x = constrainView(view.x, view.width * view.zoom, view.viewportWidth);
    view.y = constrainView(view.y, view.height * view.zoom, view.viewportHeight);
    ui["image-stage"].style.transform = `translate(${view.x}px, ${view.y}px) scale(${view.zoom})`;
    ui.viewport.dataset.pan = String(view.hand);
    ui.viewport.dataset.panning = String(Boolean(view.pan));
    controls();
}

function fitFrame(reset = false) {
    if (!ui.image.naturalWidth || ui["image-stage"].hidden) return;
    const width = ui.viewport.clientWidth;
    const height = ui.viewport.clientHeight;
    if (!width || !height) return;
    const sameSize = width === view.viewportWidth && height === view.viewportHeight;
    if (!reset && sameSize && view.width) return;
    const centerX = reset || !view.width ? .5 : (view.viewportWidth / 2 - view.x) / (view.width * view.zoom);
    const centerY = reset || !view.height ? .5 : (view.viewportHeight / 2 - view.y) / (view.height * view.zoom);
    if (reset) {
        view.zoom = 1;
        view.pan = null;
    }
    const fit = Math.min(width / ui.image.naturalWidth, height / ui.image.naturalHeight);
    view.width = ui.image.naturalWidth * fit;
    view.height = ui.image.naturalHeight * fit;
    view.viewportWidth = width;
    view.viewportHeight = height;
    ui["image-stage"].style.width = `${view.width}px`;
    ui["image-stage"].style.height = `${view.height}px`;
    view.x = width / 2 - centerX * view.width * view.zoom;
    view.y = height / 2 - centerY * view.height * view.zoom;
    updateView();
    paint();
}

function zoomTo(value, x = view.viewportWidth / 2, y = view.viewportHeight / 2) {
    if (!view.width || ui["image-stage"].hidden || state.draw?.start) return;
    const zoom = Math.max(1, Math.min(8, value));
    if (zoom === view.zoom) return;
    const ratio = zoom / view.zoom;
    view.x = x - (x - view.x) * ratio;
    view.y = y - (y - view.y) * ratio;
    view.zoom = zoom;
    updateView();
    paint();
}

ui["zoom-in"].onclick = () => zoomTo(view.zoom * 1.25);
ui["zoom-out"].onclick = () => zoomTo(view.zoom / 1.25);
ui["zoom-fit"].onclick = () => fitFrame(true);
ui["pan-tool"].onclick = () => {
    view.hand = !view.hand;
    updateView();
};
ui.viewport.addEventListener("wheel", event => {
    if (!view.width || ui["image-stage"].hidden || event.ctrlKey || !event.deltaY) return;
    event.preventDefault();
    const rect = ui.viewport.getBoundingClientRect();
    zoomTo(view.zoom * (event.deltaY < 0 ? 1.15 : 1 / 1.15), event.clientX - rect.left, event.clientY - rect.top);
}, {passive: false});
ui.viewport.addEventListener("pointerdown", event => {
    if (!view.width || ui["image-stage"].hidden || state.draw?.start) return;
    if (event.button !== 1 && !(event.button === 0 && (view.hand || !state.draw))) return;
    if (view.zoom <= 1 && !view.hand && event.button !== 1) return;
    event.preventDefault();
    event.stopPropagation();
    view.pan = {pointer: event.pointerId, x: event.clientX - view.x, y: event.clientY - view.y};
    ui.viewport.setPointerCapture(event.pointerId);
    updateView();
}, {capture: true});
ui.viewport.addEventListener("pointermove", event => {
    if (view.pan?.pointer !== event.pointerId) return;
    view.x = event.clientX - view.pan.x;
    view.y = event.clientY - view.pan.y;
    updateView();
});
ui.viewport.addEventListener("lostpointercapture", event => {
    if (view.pan?.pointer !== event.pointerId) return;
    view.pan = null;
    updateView();
});
new ResizeObserver(() => fitFrame()).observe(ui.viewport);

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
    clearMasks();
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
    view.hand = false;
    fitFrame(true);
    renderDetections();
});
ui.image.addEventListener("error", () => {
    ui.empty.textContent = "Исходный кадр не найден";
    ui.empty.hidden = false;
    ui["image-stage"].hidden = true;
    controls();
});
async function loadQueue(frameName = null) {
    state.frame = null;
    state.dirty = false;
    state.queue = {review: [], clean: []};
    state.all = [];
    state.allNames = [];
    ui["image-stage"].hidden = true;
    ui.empty.hidden = false;
    ui.empty.textContent = "Загрузка очереди…";
    renderDetections();
    state.queue = await api(projectPath());
    if (state.bucket === "review") await loadReasons();
    if (state.bucket === "all") {
        state.all = await api(projectPath() + "/frames");
        state.allNames = state.all.map(frame => frame.name);
    }
    const configs = await api("/api/workspace/classes?project=" + encode(ui.projects.value));
    const validConfigs = configs.filter(config => !config.error);
    classColors = Object.assign({}, ...validConfigs.slice().reverse().map(config => config.colors || {}), configs[0]?.colors || {});
    if (!spot) {
        const classOptions = validConfigs[0]?.classes || [];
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
    const requestedIndex = frameName === null ? -1 : frames().indexOf(frameName);
    state.index = requestedIndex >= 0 ? requestedIndex : Math.min(state.index, Math.max(0, frames().length - 1));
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
    const source = current();
    if (!source || !state.frame) return;
    action(async () => {
        let target = source;
        if (source.bucket === "raw") {
            target = await api(framePath() + "/start", {method: "POST"});
        }
        if (target.bucket === "clean") {
            const path = projectPath() + "/clean/" + encode(target.id);
            const revision = source.bucket === "clean" ? state.frame.revision : (await api(path)).revision;
            await api(path + "/reopen", {
                method: "POST", headers: {"Content-Type": "application/json"},
                body: JSON.stringify({revision, request_recheck: false}),
            });
        }
        if (state.bucket !== "all") state.bucket = "review";
        await loadQueue(state.bucket === "all" ? source.name : target.id);
    });
};
ui["frame-search"].onsubmit = event => {
    event.preventDefault();
    if (state.busy || state.bucket !== "all") return;
    const value = ui["frame-query"].value.trim().toLocaleLowerCase();
    if (!value) return;
    const name = frames().find(frame => frame.toLocaleLowerCase().includes(value));
    if (!name) {
        feedback("Кадр с таким именем не найден", true);
        return;
    }
    const index = frames().indexOf(name);
    if (index === state.index || !canLeave()) return;
    state.index = index;
    action(loadFrame);
};
ui["class-picker"].onchange = () => { controls(); renderDetections(); };

const canLeave = () => !state.dirty || confirm("Уйти без сохранения изменений?");
ui["reason-filter"].onchange = () => {
    if (!canLeave()) {
        ui["reason-filter"].value = reasonFilter;
        return;
    }
    reasonFilter = ui["reason-filter"].value;
    state.index = 0;
    action(loadFrame);
};
ui.projects.addEventListener("change", () => {
    if (!canLeave()) { ui.projects.value = state.selectedProject; return; }
    state.selectedProject = ui.projects.value;
    reasonFilter = "";
    reasonProject = "";
    ui["frame-query"].value = "";
    state.index = 0;
    action(loadQueue);
});
for (const bucket of ["review", "clean", "all"]) ui[bucket].onclick = () => {
    if (state.bucket === bucket || !canLeave()) return;
    state.bucket = bucket;
    state.index = 0;
    action(loadQueue);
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
    if (!canEditFrame()) return;
    const empty = !state.frame.detections.some(det => (det.qc_bucket || "accepted") === "accepted");
    if (finish && empty && !confirm("Завершить кадр без подтверждённых объектов?")) return;
    action(async () => {
        const edits = state.frame.detections.filter(det => det.edited).map(det => ({
            index: det.index, status: det.qc_bucket || "accepted", label: det.class,
            bbox: det.geometry || det.index === null ? det.bbox : null,
            polygon: det.geometry === "polygon" ? det.polygon : null,
            geometry: det.geometry || null,
        }));
        const original = current();
        const keepChecked = original.bucket === "clean" && !empty
            && !state.frame.detections.some(det => det.qc_bucket === "needs_review");
        if (state.bucket === "all" && original.bucket !== "review") {
            let target = original;
            if (original.bucket === "raw") {
                target = await api(framePath() + "/start", {method: "POST"});
            }
            if (target.bucket === "clean") {
                const path = projectPath() + "/clean/" + encode(target.id);
                const revision = original.bucket === "clean" ? state.frame.revision : (await api(path)).revision;
                await api(path + "/reopen", {
                    method: "POST", headers: {"Content-Type": "application/json"},
                    body: JSON.stringify({revision, request_recheck: false}),
                });
            }
            const reviewPath = projectPath() + "/review/" + encode(target.id);
            state.all[state.index] = {...original, id: target.id, bucket: "review"};
            state.frame.revision = (await api(reviewPath)).revision;
        }
        const result = await api(framePath(), {
            method: "PUT", headers: {"Content-Type": "application/json"},
            body: JSON.stringify({revision: state.frame.revision, edits, finish: finish || keepChecked, confirm_empty: finish && empty}),
        });
        state.dirty = false;
        if (finish) {
            if (reasonProject === projectPath()) removeReasonFrame(current().id);
            if (state.bucket === "all") state.index = Math.min(state.index + 1, frames().length - 1);
            await loadQueue();
        } else if (keepChecked) {
            await loadQueue(original.name);
        } else {
            state.frame.revision = result.revision;
            if (state.bucket === "review") {
                await refreshReasonFrame(original.id);
                if (reasonFilter && !frames().includes(original.id)) {
                    reasonIndex[reasonFilter] ??= [];
                    reasonIndex[reasonFilter].splice(state.index, 0, original.id);
                }
                renderReasons();
            }
            const frame = await api(framePath());
            frame.detections.forEach((det, index) => { det.index = index; });
            state.frame = frame;
            paint();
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
    if (event.code === "KeyN" && state.draw?.tool === "polygon" && !event.repeat
        && !event.ctrlKey && !event.metaKey && !event.altKey
        && !event.target.matches("input, select, textarea, [contenteditable=true]")) {
        event.preventDefault();
        closePolygon();
        return;
    }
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
