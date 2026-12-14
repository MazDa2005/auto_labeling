from frontend.shared import (
    PROJECTS_DIR,
    api_get,
    api_post,
    find_yolo_split_dir,
    get_projects,
    has_yolo_dataset,
    st,
    time,
)


def render():
    st.title("Обучение student-модели")

    projects = get_projects()
    projects_with_dataset = [p for p in projects if has_yolo_dataset(p)]

    if not projects_with_dataset:
        st.warning("Нет проектов с готовым YOLO-датасетом. Сначала пройди 'Конвертация' (или 'Объединение датасетов' для нескольких проектов).")
        st.stop()

    selected_project = st.selectbox(
        "Проект для обучения",
        projects_with_dataset,
        help="Можно выбрать как обычный проект после 'Конвертации', так и уже объединённый через 'Объединение датасетов'",
    )

    val_images, _ = find_yolo_split_dir(PROJECTS_DIR / selected_project / "dataset_yolo", "val")
    if val_images is None:
        st.caption("️ У этого проекта нет отдельного val-сплита — val будет совпадать с train, "
                   "метрики валидации будут оптимистичными.")

    run_name = st.text_input("Название запуска (run name)", value="run_1")

    col1, col2 = st.columns(2)
    with col1:
        base_model = st.selectbox("Базовая модель (transfer learning)", ["yolo11n-seg.pt", "yolo11s-seg.pt", "yolo11m-seg.pt", "yolo11l-seg.pt"])
        epochs = st.number_input("Эпохи", min_value=1, max_value=1000, value=100)
        imgsz = st.selectbox("Размер изображения", [416, 512, 640, 768, 960, 1024, 1280], index=2)
    with col2:
        batch = st.number_input("Batch size", min_value=1, max_value=256, value=16)
        device = st.selectbox("Устройство", ["0", "cpu"], help="'0' — первая GPU, 'cpu' — без GPU")

    if st.button("Запустить обучение", width="stretch"):
        data_yaml_path = PROJECTS_DIR / selected_project / "dataset_yolo" / "data.yaml"

        payload = {
            "project": selected_project,
            "run_name": run_name,
            "base_model": base_model,
            "epochs": int(epochs),
            "imgsz": int(imgsz),
            "batch": int(batch),
            "device": device,
        }

        if data_yaml_path.exists():
            payload["data_yaml"] = str(data_yaml_path)

        result = api_post("/train-model", payload)

        if "task_id" in result:
            st.session_state["train_task_id"] = result["task_id"]
            st.session_state["train_task_project"] = selected_project
            st.rerun()

    # Прогресс обучения показываем отдельным блоком
    if "train_task_id" in st.session_state:
        st.markdown("---")
        st.subheader(f"Прогресс: {st.session_state.get('train_task_project', '')}")

        status = api_get(f"/task/{st.session_state['train_task_id']}")
        st.progress(min(1.0, max(0.0, status.get("progress", 0.0))))
        st.text(f"Статус: {status.get('status')} — {status.get('message')}")

        if status.get("status") in ("done", "failed"):
            if status.get("status") == "done":
                st.success("Обучение завершено!")
            else:
                st.error("Обучение завершилось с ошибкой")
            if st.button("Очистить статус"):
                del st.session_state["train_task_id"]
                st.session_state.pop("train_task_project", None)
                st.rerun()
        else:
            time.sleep(3)
            st.rerun()
