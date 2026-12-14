from frontend.shared import (
    PROJECTS_DIR,
    api_get,
    api_post,
    default_classes_file,
    get_projects,
    list_class_files,
    load_class_names_from_file,
    st,
    time,
)


def render():
    st.title("️Запуск пайплайна детекции")

    projects = get_projects()
    if not projects:
        st.warning("Нет проектов.")
        st.stop()

    selected_project = st.selectbox("Выберите проект", projects)
    project_dir = PROJECTS_DIR / selected_project

    frames_dir = project_dir / "frames"
    if not frames_dir.exists() or not any(path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} for path in frames_dir.iterdir()):
        st.error(f" Кадры не найдены в {frames_dir}")
        st.stop()

    available_classes_files = list_class_files(selected_project)

    if not available_classes_files:
        available_classes_files = [str(default_classes_file(selected_project))]

    selected_classes_file = st.selectbox(
        "Файл классов (classes.json)",
        available_classes_files,
        help="Выберите файл, если пайплайн запускается по отдельной группе классов",
    )

    try:
        class_names = load_class_names_from_file(selected_classes_file)
    except Exception as e:
        st.error(f"Не удалось прочитать классы из {selected_classes_file}: {e}")
        class_names = []
    if "pipeline_classes_select" not in st.session_state:
        st.session_state.pipeline_classes_select = list(class_names)

    col_reset, col_count = st.columns([1, 3])
    with col_reset:
        if st.button("Выбрать все классы"):
            st.session_state.pipeline_classes_select = list(class_names)
            st.rerun()

    selected_classes = st.multiselect(
        "Классы для детекции",
        class_names,
        key="pipeline_classes_select",
    )

    with col_count:
        if len(selected_classes) < len(class_names):
            missing = [c for c in class_names if c not in selected_classes]
            st.warning(
                f"Выбрано {len(selected_classes)} из {len(class_names)} классов. "
                f"Не выбраны: {', '.join(missing)}"
            )
        else:
            st.success(f"Выбраны все {len(class_names)} классов")

    if st.button("Запустить пайплайн", width="stretch", disabled=not selected_classes):
        with st.spinner("Запуск пайплайна..."):
            result = api_post("/run-pipeline", {
                "project": selected_project,
                "classes": selected_classes,
                "classes_file": selected_classes_file,   # ← добавлено
            })
            if "task_id" in result:
                task_id = result["task_id"]
                st.info(f"Задача запущена: {task_id}")

                progress_bar = st.progress(0)
                status_text = st.empty()

                while True:
                    status = api_get(f"/task/{task_id}")
                    progress_bar.progress(status.get("progress", 0))
                    status_text.text(f"Статус: {status.get('status')} - {status.get('message')}")

                    if status.get("status") in ["done", "failed"]:
                        break
                    time.sleep(2)

                if status.get("status") == "done":
                    st.success("✅ Пайплайн завершен!")
                else:
                    st.error(f"❌ Ошибка: {status.get('message')}")
