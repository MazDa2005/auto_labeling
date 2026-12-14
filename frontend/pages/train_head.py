from frontend.shared import (
    COCO_HEADS,
    PROJECTS_DIR,
    Path,
    api_get,
    api_post,
    get_old_head_options,
    get_projects,
    has_yolo_dataset,
    st,
    time,
)


def render():
    st.title("Обучение новой головы (Вариант A)")
    st.markdown("""
    Обучает новую Segment-голову поверх **замороженного backbone** старой модели.
    После этого шага можно собрать единую merged-модель на странице **Merged-модель**.

    ⚠️ Выбирай в качестве базовых весов **ту же модель**, которую потом будешь мёржить —
    иначе backbone нового и старого чекпоинта разойдутся.
    """)

    projects = get_projects()
    projects_with_runs = [p for p in projects if (PROJECTS_DIR / p / "runs").exists()]

    col1, col2 = st.columns(2)
    with col1:
        head_options = get_old_head_options(projects_with_runs)
        selected_old = st.selectbox(
            "Старая голова (базовые веса)",
            list(head_options.keys()),
            key="head_base_select",
        )
        old_weights = head_options[selected_old]
        st.caption(f"`{old_weights}`")
        if selected_old in COCO_HEADS and not Path(old_weights).exists():
            st.caption("Файла .pt нет рядом — ultralytics скачает его при первом запуске обучения.")

    with col2:
        projects_with_dataset = [p for p in projects if has_yolo_dataset(p)]
        if not projects_with_dataset:
            st.warning("Нет проектов с датасетом новых классов.")
            st.stop()
        new_head_project = st.selectbox(
            "Проект с датасетом НОВЫХ классов",
            projects_with_dataset,
            key="head_new_project",
        )
        new_dataset_dir = PROJECTS_DIR / new_head_project / "dataset_yolo"
        st.caption(f"датасет: `{new_dataset_dir}`")
    run_name = st.text_input("Название запуска новой головы", value="new_head_v1", key="head_run_name")

    c1, c2, c3 = st.columns(3)
    with c1:
        epochs = st.number_input("Эпохи", 1, 500, 100, key="head_epochs")
        imgsz = st.selectbox("Размер изображения", [416, 512, 640, 768], index=2, key="head_imgsz")
    with c2:
        batch = st.number_input("Batch size", 1, 128, 16, key="head_batch")
        device = st.selectbox("Устройство", ["0", "cpu"], key="head_device")
    with c3:
        patience = st.number_input("Patience (early stop)", 10, 200, 50, key="head_patience")

    if st.button("🚀 Запустить обучение головы", type="primary", use_container_width=True):
        result = api_post("/train-model", {
            "project": new_head_project,
            "run_name": run_name,
            "base_model": old_weights,   # train_new_head отличается от train_student тем, что base_model — это .pt, а не архитектура
            "epochs": int(epochs),
            "imgsz": int(imgsz),
            "batch": int(batch),
            "device": device,
        })
        if "task_id" in result:
            st.session_state["head_task_id"] = result["task_id"]
            st.rerun()

    if "head_task_id" in st.session_state:
        st.markdown("---")
        status = api_get(f"/task/{st.session_state['head_task_id']}")
        st.progress(min(1.0, max(0.0, status.get("progress", 0.0))))
        st.text(f"Статус: {status.get('status')} — {status.get('message')}")
        if status.get("status") in ("done", "failed"):
            if status.get("status") == "done":
                st.success("✅ Голова обучена! Перейди на страницу **Merged-модель** для сборки.")
            else:
                st.error("Ошибка обучения")
            if st.button("Очистить статус", key="head_clear"):
                del st.session_state["head_task_id"]
                st.rerun()
        else:
            time.sleep(3)
            st.rerun()
