from frontend.shared import (
    Path,
    api_get,
    api_post,
    pd,
    st,
    time,
)


def render():
    st.title("Бенчмарк модели")
    st.markdown("Оценка качества (mAP) и скорости (FPS) обученной модели.")

    # 1. Получаем списки с сервера
    models_resp = api_get("/benchmark/models")
    datasets_resp = api_get("/benchmark/datasets")
    models = models_resp.get("models", [])
    datasets = datasets_resp.get("datasets", [])

    if not models:
        st.warning("⚠️ Обученные модели не найдены. Сначала обучите модель.")
        st.stop()
    if not datasets:
        st.warning("⚠️ Датасеты не найдены. Сначала выполните конвертацию или объединение.")
        st.stop()

    # 2. Селекторы
    col1, col2 = st.columns(2)
    with col1:
        selected_model = st.selectbox("Модель", options=models, format_func=lambda x: x["name"])
    with col2:
        selected_dataset = st.selectbox("Датасет", options=datasets, format_func=lambda x: x["name"])

    # 3. Параметры
    with st.expander("️Параметры бенчмарка", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        streams = c1.text_input("Потоки (через запятую)", "1,2,4,8")
        duration = c2.number_input("Длительность (сек)", 5, 120, 15)
        conf = c3.slider("Confidence threshold", 0.1, 0.9, 0.25, 0.05)
        imgsz = c4.selectbox("Размер изображения", [320, 416, 512, 640, 768, 960, 1024, 1080, 1280], index=3)

    plots = st.checkbox("Сохранить графики валидации")

    # 4. Кнопка запуска
    if st.button("Запустить бенчмарк", type="primary", use_container_width=True):
        ds_path = Path(selected_dataset["data_yaml"]).parent
        images_dir = str(ds_path / "val" / "images")
        if not Path(images_dir).exists():
            images_dir = str(ds_path / "images" / "val")

        payload = {
            "weights": selected_model["path"],
            "data_yaml": selected_dataset["data_yaml"],
            "images_dir": images_dir,
            "streams": streams,
            "duration": duration,
            "conf": conf,
            "imgsz": imgsz,
            "plots": plots
        }

        res = api_post("/benchmark", payload)
        if "task_id" in res:
            st.session_state["bench_task_id"] = res["task_id"]
            st.rerun()

    # 5. Отображение прогресса и результатов
    if "bench_task_id" in st.session_state:
        task_id = st.session_state["bench_task_id"]
        status = api_get(f"/task/{task_id}")

        st.progress(status.get("progress", 0.0), text=status.get("message", "Выполняется..."))

        if status.get("status") == "done":
            st.success("✅ Бенчмарк завершён!")
            result = status.get("result", {})

            if "quality" in result:
                st.subheader("Метрики качества")
                overall = result["quality"].get("overall", {})
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Precision", f"{overall.get('precision', 0):.3f}")
                c2.metric("Recall", f"{overall.get('recall', 0):.3f}")
                c3.metric("mAP50", f"{overall.get('mAP50', 0):.3f}")
                c4.metric("mAP50-95", f"{overall.get('mAP50-95', 0):.3f}")

                st.markdown("#### По классам:")
                class_data = []
                for cls, metrics in result["quality"].get("per_class", {}).items():
                    class_data.append({
                        "Класс": cls,
                        "Precision": f"{metrics.get('precision', 0):.3f}",
                        "Recall": f"{metrics.get('recall', 0):.3f}",
                        "mAP50": f"{metrics.get('mAP50', 0):.3f}",
                        "mAP50-95": f"{metrics.get('mAP50-95', 0):.3f}"
                    })
                st.dataframe(pd.DataFrame(class_data), use_container_width=True, hide_index=True)

            for filename, path in result.get("plots", {}).items():
                st.image(path, caption=filename)

            if "speed" in result:
                st.subheader("Скорость (FPS)")
                speed_data = []
                for streams_count, metrics in result["speed"].items():
                    speed_data.append({
                        "Потоков": int(streams_count),
                        "Суммарный FPS": metrics.get("aggregate_fps", 0),
                        "На поток FPS": metrics.get("per_stream_fps", 0),
                        "Всего кадров": metrics.get("total_frames", 0)
                    })
                df_speed = pd.DataFrame(speed_data).sort_values("Потоков")
                st.dataframe(df_speed, use_container_width=True, hide_index=True)

                st.markdown("#### График производительности:")
                st.line_chart(df_speed.set_index("Потоков")[["Суммарный FPS", "На поток FPS"]])

            # Кнопка очистки
            if st.button(" Очистить результат и запустить новый"):
                del st.session_state["bench_task_id"]
                st.rerun()

        elif status.get("status") == "failed":
            st.error(f"❌ Ошибка: {status.get('message')}")
            if st.button("🔄 Попробовать снова"):
                del st.session_state["bench_task_id"]
                st.rerun()
        else:

            time.sleep(3)
            st.rerun()
