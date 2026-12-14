from config.paths import default_classes_file
from frontend.shared import (
    PROJECTS_DIR,
    Path,
    api_get,
    api_post,
    get_projects,
    json,
    st,
    time,
)


def render():
    st.title("Тест обученной модели")

    projects = get_projects()
    projects_with_runs = [p for p in projects if (PROJECTS_DIR / p / "runs").exists()]

    if not projects_with_runs:
        st.warning("️Нет обученных моделей. Сначала обучи модель на вкладке 'Обучение'.")
        st.stop()

    selected_project = st.selectbox("Проект с обученной моделью", projects_with_runs)

    runs_info = api_get(f"/training-runs/{selected_project}")
    runs = runs_info.get("runs", [])

    if not runs:
        st.warning("⚠️ В этом проекте нет завершённых запусков обучения (best.pt не найден).")
        st.stop()

    run_names = [r["name"] for r in runs]
    selected_run = st.selectbox("Запуск (run)", run_names)
    weights_path = next(r["weights_path"] for r in runs if r["name"] == selected_run)

    conf = st.slider("Порог уверенности (confidence)", 0.05, 0.95, 0.25, 0.05)

    uploaded_file = st.file_uploader(
        "Загрузи картинку или видео для теста",
        type=["jpg", "jpeg", "png", "mp4", "avi", "mov"],
    )

    if uploaded_file and st.button("🧪 Запустить тест", width="stretch"):
        test_dir = PROJECTS_DIR / selected_project / "test_uploads"
        test_dir.mkdir(parents=True, exist_ok=True)

        input_path = test_dir / uploaded_file.name
        with open(input_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        output_path = test_dir / f"result_{Path(uploaded_file.name).stem}{Path(uploaded_file.name).suffix}"
        if output_path.suffix.lower() in (".mp4", ".avi", ".mov"):
            output_path = output_path.with_suffix(".mp4")

        with st.spinner("Инференс..."):
            data_yaml_path = PROJECTS_DIR / selected_project / "dataset_yolo" / "data.yaml"

            payload = {
                "weights_path": weights_path,
                "input_path": str(input_path),
                "output_path": str(output_path),
                "conf": conf,
                "project": selected_project,
                "classes_file": str(default_classes_file()),
            }

            if data_yaml_path.exists():
                payload["data_yaml"] = str(data_yaml_path)

            result = api_post("/test-model", payload)

            if "task_id" in result:
                task_id = result["task_id"]
                status = {}
                while True:
                    status = api_get(f"/task/{task_id}")
                    if status.get("status") in ("done", "failed"):
                        break
                    time.sleep(2)

                if status.get("status") == "done":
                    st.success("✅ Готово!")
                    if output_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                        st.image(str(output_path), width="stretch")
                    else:
                        st.video(str(output_path))

                    result_json_path = output_path.with_suffix(".json")
                    if result_json_path.exists():
                        with open(result_json_path, "r", encoding="utf-8") as f:
                            result_data = json.load(f)
                        st.json(result_data)
                else:
                    st.error(f"❌ Ошибка: {status.get('message')}")
