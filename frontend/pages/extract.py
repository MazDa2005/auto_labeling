from frontend.shared import (
    PROJECTS_DIR,
    api_get,
    api_post,
    get_projects,
    st,
    time,
)


def render():
    st.title("Извлечение кадров из видео")

    projects = get_projects()
    if not projects:
        st.warning("️Нет проектов. Создайте проект на вкладке 'Загрузка'.")
        st.stop()

    selected_project = st.selectbox("Выберите проект", projects)
    project_dir = PROJECTS_DIR / selected_project

    video_path = project_dir / "video.mp4"
    if not video_path.exists():
        st.error(f" Видео не найдено в {video_path}")
        st.stop()

    fps = st.slider("Кадров в секунду", 1, 30, 5)

    if st.button("Извлечь кадры", width="stretch"):
        with st.spinner("Извлечение кадров..."):
            result = api_post("/extract-frames", {"project": selected_project, "fps": fps})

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
                    st.success("✅ Кадры успешно извлечены!")
                else:
                    st.error(f" Ошибка: {status.get('message')}")
