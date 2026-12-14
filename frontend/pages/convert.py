from frontend.shared import (
    PROJECTS_DIR,
    api_get,
    api_post,
    default_classes_file,
    get_projects,
    list_class_files,
    shutil,
    st,
    time,
)


def render():
    st.title("Конвертация в YOLO формат")

    projects = get_projects()
    if not projects:
        st.warning("Нет проектов.")
        st.stop()

    selected_project = st.selectbox("Выберите проект", projects)
    project_dir = PROJECTS_DIR / selected_project

    clean_dir = project_dir / "ann" / "clean"
    if not clean_dir.exists() or not list(clean_dir.glob("*.json")):
        st.warning("Нет данных для конвертации. Проверьте все детекции в Review.")
        st.stop()
    available_classes_files = list_class_files(selected_project)

    if not available_classes_files:
        available_classes_files = [str(default_classes_file(selected_project))]

    default_index = 0
    if str(default_classes_file(selected_project)) in available_classes_files:
        default_index = available_classes_files.index(str(default_classes_file(selected_project)))

    selected_classes_file = st.selectbox(
        "Файл классов",
        available_classes_files,
        index=default_index,
        help="Используется при конвертации в YOLO"
    )

    val_ratio = st.slider(
        "Доля val",
        min_value=0.05,
        max_value=0.5,
        value=0.2,
        step=0.05,
        help="Если backend и convert_to_yolo_seg.py поддерживают --val-ratio"
    )
    if st.button("Конвертировать в YOLO", width="stretch"):
        with st.spinner("Конвертация..."):
            result = api_post("/convert-to-yolo", {
                "project": selected_project,
                "classes_file": selected_classes_file,
                "val_ratio": val_ratio,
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
                    st.success("✅ Конвертация завершена!")

                    dataset_dir = project_dir / "dataset_yolo"
                    if dataset_dir.exists():
                        zip_path = dataset_dir / f"{selected_project}_dataset.zip"
                        shutil.make_archive(str(zip_path.with_suffix("")), 'zip', dataset_dir)

                        with open(zip_path, "rb") as f:
                            st.download_button(
                                "📥 Скачать датасет",
                                data=f.read(),
                                file_name=f"{selected_project}_dataset.zip",
                                mime="application/zip"
                            )
                else:
                    st.error(f"❌ Ошибка: {status.get('message')}")
