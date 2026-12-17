const content = document.querySelector("#content");
const encode = encodeURIComponent;
const uiGroups = {
    "": [["overview", "Обзор"]],
    "Разметка": [["upload", "Загрузка"], ["extract", "Извлечение кадров"], ["pipeline", "Авторазметка"],
        ["review", "Проверка кадров"], ["spot-check", "Выборочный контроль"]],
    "Датасеты": [["export", "Экспорт в YOLO"], ["merge-projects", "Объединение проектов"],
        ["merge-datasets", "Объединение датасетов"]],
    "Модели": [["train", "Обучение"], ["test-model", "Проверка модели"], ["benchmark", "Бенчмарк"],
        ["train-head", "Обучение головы"], ["merged-model", "Объединённая модель"]],
};
const routes = Object.fromEntries(Object.values(uiGroups).flat());
const demo = Boolean(window.workspaceDemo);
const pretrained = ["yolo11n-seg.pt", "yolo11s-seg.pt", "yolo11m-seg.pt", "yolo11l-seg.pt"];
let rendered = 0;

function element(tag, text, props = {}) {
    const node = document.createElement(tag);
    Object.assign(node, props);
    if (text !== null && text !== undefined) node.textContent = text;
    return node;
}
async function request(path, options) {
    const response = await (window.workspaceDemo?.fetch ?? window.fetch.bind(window))(path, options);
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Проверьте параметры запроса");
    return data;
}
const post = (path, data) => request(path, {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data),
});
const workspace = suffix => "/api/workspace" + suffix;
const projectUpload = (project, kind, file) =>
    request(workspace(`/upload/${encode(project)}/${kind}/${encode(file.name)}`), {method: "PUT", body: file});
const artifactUrl = path => window.workspaceDemo?.artifact ?? workspace("/artifact?path=" + encode(path));

function field(name, label, options = {}) {
    const type = options.type ?? "text";
    const choices = options.choices;
    const input = choices ? element("select") : element("input", null, {type});
    input.name = name;
    input.required = options.required ?? !options.multiple;
    input.disabled = options.disabled ?? false;
    if (options.multiple) input.multiple = true;
    if (choices) replaceOptions(input, choices, options.value);
    else if (type !== "file" && options.value !== undefined) input.value = options.value;
    for (const attr of ["accept", "min", "max", "step"]) if (options[attr] !== undefined) input[attr] = options[attr];
    if (type === "checkbox") { input.required = false; input.checked = Boolean(options.value); }
    const wrapper = element("label", label);
    wrapper.append(input);
    return wrapper;
}

function replaceOptions(select, choices, selected) {
    select.replaceChildren();
    for (const entry of choices) {
        const [value, label] = Array.isArray(entry) ? entry : [entry, entry];
        select.append(new Option(label, value, false, value === selected || selected?.includes?.(value) === true));
    }
}
const projectField = (projects, options = {}) => field("project", "Проект", {choices: projects.map(p => p.name), ...options});
const number = (name, label, value, min, max, step = 1) => field(name, label, {type: "number", value, min, max, step});
const confidence = () => number("conf", "Порог уверенности", .25, .05, .95, .05);
const imageSize = () => field("imgsz", "Размер изображения", {choices: [320, 416, 512, 640, 768, 960, 1024, 1080, 1280], value: 640});
const mediaFile = () => field("media", "Изображение или видео", {type: "file", accept: "image/png,image/jpeg,video/*,.avi"});
const weights = (models, name = "weights", label = "Модель") =>
    field(name, label, {choices: models.map(item => [item.path, item.name])});
const datasetProjects = projects => projects.filter(p => p.dataset);

function projectChecklist(projects, title, caption) {
    const picker = element("fieldset", null, {className: "project-picker"});
    const legend = element("legend", title);
    const search = element("input", null, {type: "search", placeholder: "Поиск по названию"});
    search.setAttribute("aria-label", "Поиск проектов по названию");
    const clear = element("button", "Снять выбор", {type: "button", disabled: true});
    const filters = element("div", null, {className: "project-filters"});
    filters.append(search, clear);

    const list = element("div", null, {className: "project-options"});
    const summary = element("div", null, {className: "project-summary"});
    const count = element("p", null, {className: "project-count"});
    count.setAttribute("role", "status");
    const tags = element("ul", null, {className: "project-tags"});
    const empty = element("p", "", {className: "project-empty", hidden: true});
    const rows = projects.map(project => {
        const input = element("input", null, {type: "checkbox", name: "projects", value: project.name});
        const row = element("label", null, {className: "project-option"});
        const title = element("span", project.name, {className: "project-name"});
        row.append(input, title);
        const description = caption?.(project);
        if (description) row.append(element("small", description, {className: "project-detail"}));
        list.append(row);
        return {input, row, name: project.name};
    });

    function filter() {
        const query = search.value.trim().toLocaleLowerCase();
        let visible = 0;
        for (const {row, name} of rows) {
            row.hidden = !name.toLocaleLowerCase().includes(query);
            if (!row.hidden) visible++;
        }
        empty.hidden = visible > 0;
        empty.textContent = rows.length ? "Проекты не найдены" : "Нет доступных проектов";
    }

    function updateSummary() {
        const selected = rows.filter(({input}) => input.checked);
        count.textContent = selected.length < 2
            ? `Выбрано: ${selected.length} · минимум 2`
            : `Выбрано: ${selected.length}`;
        clear.disabled = selected.length === 0;
        tags.replaceChildren(...selected.map(({name, input}) => {
            const item = element("li");
            const remove = element("button", name + " ×", {type: "button", className: "project-tag"});
            remove.setAttribute("aria-label", "Убрать проект " + name);
            remove.onclick = () => {
                input.checked = false;
                input.dispatchEvent(new Event("change", {bubbles: true}));
                search.focus();
            };
            item.append(remove);
            return item;
        }));
    }

    search.addEventListener("input", filter);
    search.addEventListener("keydown", event => {
        if (event.key === "Enter") event.preventDefault();
    });
    picker.addEventListener("change", updateSummary);
    clear.onclick = () => {
        for (const {input} of rows) input.checked = false;
        picker.dispatchEvent(new Event("change", {bubbles: true}));
        search.focus();
    };
    list.append(empty);
    summary.append(count, tags);
    picker.append(legend, filters, list, summary);
    filter();
    updateSummary();
    return picker;
}

function formPanel(container, label, fields, submit) {
    const form = element("form");
    const result = element("div", null, {className: "result"});
    const message = element("p", null, {className: "feedback"});
    message.setAttribute("role", "status");
    const button = element("button", label, {type: "submit", className: "primary"});
    form.append(...fields, button);
    container.append(form, message, result);
    const projectPicker = form.querySelector(".project-picker");
    const selectionReady = () => !projectPicker || projectPicker.querySelectorAll("input[name=projects]:checked").length >= 2;
    let submitting = false;
    const updateSubmit = () => { button.disabled = submitting || !selectionReady(); };
    if (projectPicker) {
        projectPicker.addEventListener("change", updateSubmit);
        updateSubmit();
    }
    form.addEventListener("submit", async event => {
        event.preventDefault();
        if (submitting || !selectionReady()) return;
        submitting = true;
        updateSubmit();
        message.classList.remove("error");
        message.textContent = "";
        result.replaceChildren();
        const data = new FormData(form);
        try {
            await submit(data, {message, result, form});
        } catch (error) {
            message.textContent = error.message;
            message.classList.add("error");
        } finally {
            submitting = false;
            updateSubmit();
        }
    });
    return form;
}

async function task(path, payload, context) {
    const job = await post(path, payload);
    const progress = element("progress", null, {max: 1, value: 0});
    context.result.append(progress);
    while (true) {
        const status = await request("/task/" + encode(job.task_id));
        progress.value = status.progress || 0;
        context.message.textContent = status.message || status.status;
        if (status.status === "done") return status.result || {};
        if (status.status === "failed") throw new Error(status.message || "Задача завершилась ошибкой");
        if (!context.form.isConnected) return {};
        await new Promise(resolve => setTimeout(resolve, demo ? 300 : 1200));
    }
}

function table(headers, rows) {
    const grid = element("table");
    const head = grid.createTHead().insertRow();
    for (const name of headers) head.append(element("th", name));
    const body = grid.createTBody();
    for (const row of rows) {
        const line = body.insertRow();
        for (const value of row) line.insertCell().textContent = value ?? "—";
    }
    return grid;
}
function metrics(entries) {
    const node = element("div", null, {className: "metrics"});
    for (const [label, value] of entries) {
        const item = element("div", label, {className: "metric"});
        item.append(element("strong", value));
        node.append(item);
    }
    return node;
}
function download(result, project) {
    if (demo) {
        const file = new Blob(["Демонстрационный результат"], {type: "text/plain"});
        result.append(element("a", "Скачать демо-результат", {href: URL.createObjectURL(file), download: "demo.txt", className: "button"}));
        return;
    }
    result.append(element("a", "Скачать ZIP", {href: workspace("/dataset/" + encode(project)), className: "button"}));
}

async function classSelectors(form, includeNames = false) {
    const project = form.elements.project;
    const config = form.elements.classes_file;
    const list = form.elements.classes;
    let version = 0;
    let files = [];
    function updateNames() {
        if (!list) return;
        const names = files.find(item => item.path === config.value)?.classes || [];
        replaceOptions(list, names, names);
    }
    async function refresh() {
        const expected = ++version;
        const data = await request(workspace("/classes" + (project?.value ? "?project=" + encode(project.value) : "")));
        if (expected !== version) return;
        files = data.filter(item => !item.error);
        replaceOptions(config, files.map(item => [item.path, item.name]));
        updateNames();
        if (!files.length && includeNames) throw new Error("Нет корректных конфигов классов");
    }
    config.addEventListener("change", updateNames);
    project?.addEventListener("change", () => refresh().catch(error => {
        if (form.isConnected) form.nextElementSibling.textContent = error.message;
    }));
    await refresh();
}

function reviewPage(container, spotCheck) {
    const frame = element("iframe", null, {className: "review-frame", title: spotCheck ? "Выборочный контроль" : "Проверка кадров"});
    const show = percent => {
        if (demo) frame.srcdoc = window.workspaceDemo.review(spotCheck, percent);
        else frame.src = "/review?embedded=1&v=all-frames-1" + (spotCheck ? "&spot=" + percent : "");
    };
    if (spotCheck) {
        const form = element("form");
        form.append(number("percent", "Доля проверенных кадров, %", 10, 1, 100),
            element("button", "Начать выборку", {type: "submit", className: "primary"}));
        form.onsubmit = event => {
            event.preventDefault();
            show(new FormData(form).get("percent"));
        };
        container.append(form);
    } else show(100);
    container.append(frame);
}
function showMedia(container, path) {
    const url = artifactUrl(path);
    container.append(/\.mp4$/i.test(path) && !demo
        ? element("video", null, {src: url, controls: true})
        : element("img", null, {src: url, alt: "Результат проверки модели"}));
    container.append(element("a", "Скачать результат", {className: "button", href: url, download: true}));
}

async function inference(container, projects, models, mode) {
    let extra = [weights(models), confidence()];
    if (mode === "merged") extra = [weights(models), confidence(), imageSize()];
    if (mode === "dual") extra = [weights(models, "weights_old", "Старая модель"), weights(models, "weights_new", "Новая модель"),
        confidence(), field("cross_model_dedup", "Дедупликация по IoU", {type: "checkbox"})];
    if (!models.length || !projects.length) { container.append(element("p", "Для проверки нужны проект и сохранённые веса.")); return; }
    formPanel(container, "Запустить проверку", [projectField(projects), ...extra, mediaFile()], async (data, context) => {
        context.message.textContent = "Загрузка материала…";
        const upload = await projectUpload(data.get("project"), "test", data.get("media"));
        const payload = {input_path: upload.path, output_path: upload.output, conf: Number(data.get("conf"))};
        let endpoint = "/test-model";
        if (mode === "dual") {
            endpoint = "/test-model-dual";
            Object.assign(payload, {weights_old: data.get("weights_old"), weights_new: data.get("weights_new"),
                cross_model_dedup: data.has("cross_model_dedup")});
        } else if (mode === "merged") {
            endpoint = "/test-merged-model";
            Object.assign(payload, {merged_weights: data.get("weights"), imgsz: Number(data.get("imgsz"))});
        } else Object.assign(payload, {weights_path: data.get("weights"), project: data.get("project")});
        await task(endpoint, payload, context);
        if (context.form.isConnected) showMedia(context.result, upload.output);
    });
}

const pageRenderers = {
    async overview(container, projects) {
        container.append(metrics([
            ["Проекты", projects.length],
            ["На проверке", projects.reduce((total, p) => total + p.review, 0)],
            ["Датасеты YOLO", projects.filter(p => p.dataset).length],
        ]), element("h2", "Проекты"), table(["Проект", "На проверке", "Проверено", "Датасет"],
            projects.map(p => [p.name, p.review, p.clean, p.dataset ? "Готов" : "—"])));
        container.append(element("a", "Загрузить материалы", {href: "#upload", className: "button"}));
    },
    async upload(container) {
        const form = formPanel(container, "Сохранить материалы", [
            field("project", "Имя проекта", {value: "my_project"}),
            field("kind", "Источник", {choices: [["video", "Видео"], ["frames", "Готовые изображения"]]}),
            field("files", "Файлы", {type: "file", accept: "video/*,.avi,.mkv", required: true}),
        ], async (data, context) => {
            const files = data.getAll("files");
            let index = 0;
            for (const file of files) {
                context.message.textContent = `Загрузка ${++index} из ${files.length}`;
                await projectUpload(data.get("project"), data.get("kind"), file);
            }
            context.message.textContent = `Сохранено файлов: ${files.length}`;
            context.result.append(element("a", data.get("kind") === "video" ? "Извлечь кадры" : "Запустить авторазметку", {
                className: "button", href: data.get("kind") === "video" ? "#extract" : "#pipeline",
            }));
        });
        form.elements.kind.onchange = () => {
            const images = form.elements.kind.value === "frames";
            form.elements.files.multiple = images;
            form.elements.files.accept = images ? "image/jpeg,image/png,image/webp,image/bmp" : "video/*,.avi,.mkv";
            form.elements.files.value = "";
        };
    },
    async extract(container, projects) {
        formPanel(container, "Извлечь кадры", [projectField(projects.filter(p => p.video)), number("fps", "Кадров в секунду", 5, 1, 30)],
            (data, context) => task("/extract-frames", {project: data.get("project"), fps: Number(data.get("fps"))}, context));
    },
    async pipeline(container, projects) {
        const form = formPanel(container, "Запустить авторазметку", [
            projectField(projects.filter(p => p.frames)), field("classes_file", "Конфиг классов", {choices: []}),
            field("classes", "Классы", {choices: [], multiple: true, required: true}),
        ], (data, context) => task("/run-pipeline", {
            project: data.get("project"), classes_file: data.get("classes_file"), classes: data.getAll("classes"),
        }, context));
        await classSelectors(form, true);
    },
    async review(container) { reviewPage(container, false); },
    async "spot-check"(container) { reviewPage(container, true); },
    async export(container, projects) {
        const form = formPanel(container, "Экспортировать", [
            projectField(projects), field("classes_file", "Конфиг классов", {choices: []}),
            number("val_ratio", "Доля валидации", .2, .05, .5, .05),
            field("label_format", "Формат аннотаций", {choices: [["segment", "YOLO Segmentation"], ["detect", "YOLO Detection"]]}),
        ], async (data, context) => {
            const project = data.get("project");
            await task("/convert-to-yolo", {project, classes_file: data.get("classes_file"), val_ratio: Number(data.get("val_ratio")), label_format: data.get("label_format")}, context);
            download(context.result, project);
        });
        await classSelectors(form);
    },
    async "merge-projects"(container, projects) {
        const files = await request(workspace("/classes"));
        formPanel(container, "Объединить проекты", [
            projectChecklist(projects, "Проекты-группы", project => `Проверено: ${project.clean ?? 0}`),
            field("output_project", "Имя нового проекта", {value: "merged_groups"}),
            field("classes_file", "Конфиг классов", {choices: [["", "Собрать автоматически"], ...files.filter(f => !f.error).map(f => [f.path, f.name])], required: false}),
        ], (data, context) => {
            return task("/merge-projects", {projects: data.getAll("projects"), output_project: data.get("output_project"),
                classes_file: data.get("classes_file") || null}, context);
        });
    },
    async "merge-datasets"(container, projects) {
        formPanel(container, "Объединить датасеты", [
            projectChecklist(datasetProjects(projects), "Исходные датасеты"),
            field("output_project", "Имя нового проекта", {value: "merged_dataset"}),
            number("val_ratio", "Доля валидации", .2, .05, .6, .05), number("test_ratio", "Доля теста", 0, 0, .35, .05),
        ], async (data, context) => {
            const output = data.get("output_project");
            context.message.textContent = "Объединение датасетов…";
            const result = await post(workspace("/merge-datasets"), {projects: data.getAll("projects"), output_project: output,
                val_ratio: Number(data.get("val_ratio")), test_ratio: Number(data.get("test_ratio"))});
            context.message.textContent = "Датасеты объединены";
            context.result.append(table(["Выборка", "Кадры"], Object.entries(result)));
            download(context.result, output);
        });
    },
    async train(container, projects) { training(container, projects, false, []); },
    async "train-head"(container, projects) {
        const result = await request("/benchmark/models");
        training(container, projects, true, result.models);
    },
    async "test-model"(container, projects) {
        const result = await request("/benchmark/models");
        await inference(container, projects, result.models, "student");
    },
    async benchmark(container, projects) {
        const [modelList, datasetList] = await Promise.all([request("/benchmark/models"), request("/benchmark/datasets")]);
        formPanel(container, "Запустить бенчмарк", [
            weights(modelList.models), field("dataset", "Датасет", {choices: datasetList.datasets.map(d => [d.name, d.name])}),
            field("streams", "Число потоков через запятую", {value: "1,2,4,8"}),
            number("duration", "Длительность, с", 15, 1, 120), confidence(), imageSize(),
            field("plots", "Сохранить графики валидации", {type: "checkbox"}),
            field("speed_mode", "Режим потоков", {choices: [["shared", "Общая модель"], ["independent", "Отдельная модель на поток"]]}),
        ], async (data, context) => {
            const dataset = datasetList.datasets.find(d => d.name === data.get("dataset"));
            const project = projects.find(p => p.name === dataset?.name);
            if (!project?.val_images) throw new Error("У датасета нет выборки валидации");
            const result = await task("/benchmark", {weights: data.get("weights"), data_yaml: dataset.data_yaml,
                images_dir: project.val_images, speed_mode: data.get("speed_mode"), streams: data.get("streams"), duration: Number(data.get("duration")),
                conf: Number(data.get("conf")), imgsz: Number(data.get("imgsz"))}, context);
            const columns = ["precision", "recall", "mAP50", "mAP50-95"];
            const asNumber = value => Number.isFinite(value) ? value.toFixed(3) : "—";
            if (result.quality) {
                context.result.append(metrics(columns.map(key => [key, asNumber(result.quality.overall?.[key])])));
                context.result.append(table(["Класс", ...columns], Object.entries(result.quality.per_class || {})
                    .map(([key, values]) => [key, ...columns.map(column => asNumber(values[column]))])));
            }
            for (const [filename, path] of Object.entries(result.plots || {})) {
                context.result.append(element("img", null, {src: artifactUrl(path), alt: filename}));
            }
            if (result.speed) context.result.append(table(["Потоки", "Суммарный FPS", "FPS на поток", "Кадры"],
                Object.entries(result.speed).map(([key, value]) => [key, value.aggregate_fps, value.per_stream_fps, value.total_frames])));
        });
    },
    async "merged-model"(container, projects) {
        const [existing, merged] = await Promise.all([request("/benchmark/models"), request("/merged-models")]);
        const models = existing.models;
        container.append(element("h2", "Сборка модели"));
        formPanel(container, "Собрать merged-модель", [
            projectField(projects), weights([...pretrained.map(name => ({path: name, name})), ...models], "old_weights", "Старые веса"),
            weights(models, "new_weights", "Новая голова"), field("name", "Имя выходного файла", {value: "merged_model.pt"}),
        ], async (data, context) => {
            const location = await request(workspace("/project-path/" + encode(data.get("project"))));
            const name = data.get("name");
            if (!/^[\p{L}\p{N}_.-]+\.pt$/u.test(name)) throw new Error("Укажите имя файла с расширением .pt");
            const path = location.path + "/merged_models/" + name;
            await task("/build-merged-model", {old_weights: data.get("old_weights"), new_weights: data.get("new_weights"), save_path: path}, context);
            if (!demo) context.result.append(element("a", "Скачать веса", {href: artifactUrl(path), download: name, className: "button"}));
        });
        container.append(element("h2", "Merged — единая модель"));
        await inference(container, projects, merged.models, "merged");
        container.append(element("h2", "Dual — две модели"));
        await inference(container, projects, models, "dual");
    },
};

function training(container, projects, head, models) {
    const choices = head ? [...pretrained.map(name => [name, name]), ...models.map(model => [model.path, model.name])] : pretrained;
    formPanel(container, head ? "Запустить обучение головы" : "Запустить обучение", [
        projectField(datasetProjects(projects)), field("run_name", "Имя запуска", {value: head ? "new_head_v1" : "run_1"}),
        field("base_model", head ? "Старые веса" : "Базовая модель", {choices}), number("epochs", "Эпохи", 100, 1, 1000),
        imageSize(), number("batch", "Batch size", 16, 1, 256),
        field("device", "Устройство", {choices: [["0", "GPU 0"], ["cpu", "CPU"]]}),
        ...(head ? [number("patience", "Patience", 50, 1, 300)] : []),
    ], (data, context) => {
        const payload = Object.fromEntries(data);
        for (const name of ["epochs", "imgsz", "batch", "patience"]) if (name in payload) payload[name] = Number(payload[name]);
        return task(head ? "/train-head" : "/train-model", payload, context);
    });
}

async function render() {
    const version = ++rendered;
    const requested = location.hash.slice(1);
    const page = Object.prototype.hasOwnProperty.call(routes, requested) ? requested : "overview";
    for (const link of document.querySelectorAll("nav a")) {
        if (link.hash === "#" + page) link.setAttribute("aria-current", "page");
        else link.removeAttribute("aria-current");
    }
    const section = element("section");
    section.append(element("h1", routes[page]));
    if (demo) section.append(element("p", "Демо: тестовые данные и имитация задач", {className: "caption"}));
    content.replaceChildren(section);
    try {
        const projects = page === "upload" || page === "review" || page === "spot-check" ? [] : await request(workspace("/projects"));
        if (version === rendered) await pageRenderers[page](section, projects);
    } catch (error) {
        if (version === rendered) section.append(element("p", error.message, {className: "feedback error"}));
    }
}

const navigation = document.querySelector("#navigation");
for (const [group, pages] of Object.entries(uiGroups)) {
    if (group) navigation.append(element("h2", group));
    for (const [route, label] of pages) navigation.append(element("a", label, {href: "#" + route}));
}
window.addEventListener("hashchange", render);
render();
