from frontend.shared import (
    COCO_HEADS,
    PROJECTS_DIR,
    Path,
    api_get,
    api_post,
    get_old_head_options,
    get_projects,
    st,
    time,
)


def render():
    st.title("Merged-модель (Вариант A)")
    st.markdown("""
    **Шаг 1:** Собрать единую модель из базового чекпоинта + новой головы → `merged_model.pt`.
    **Шаг 2:** Протестировать на картинке/видео.
    """)

    projects = get_projects()
    projects_with_runs = [p for p in projects if (PROJECTS_DIR / p / "runs").exists()]

    if not projects_with_runs:
        st.warning("Нет обученных моделей.")
        st.stop()

        st.subheader("1. Сборка merged-модели")
    col1, col2 = st.columns(2)
    with col1:
        old_options = get_old_head_options(projects_with_runs)
        selected_old = st.selectbox(
            "Старая (базовая) модель",
            list(old_options.keys()),
            key="mg_old_select",
        )
        old_weights = old_options[selected_old]
        st.caption(f"`{old_weights}`")
        if selected_old in COCO_HEADS:
            st.info(
                "Новая голова (справа) должна быть обучена именно на этой базовой модели, "
                "иначе backbone не совпадёт при мердже."
            )
    with col2:
        new_proj = st.selectbox("Проект новой головы", projects_with_runs, key="mg_new_proj")
        runs_new = api_get(f"/training-runs/{new_proj}").get("runs", [])
        if not runs_new:
            st.warning("Нет best.pt")
            st.stop()
        new_run = st.selectbox("Запуск новой головы", [r["name"] for r in runs_new], key="mg_new_run")
        new_weights = next(r["weights_path"] for r in runs_new if r["name"] == new_run)
        st.caption(f"`{new_weights}`")

    merged_save_path = st.text_input(
        "Куда сохранить merged_model.pt",
        value=str(PROJECTS_DIR / new_proj / "merged_models" / "merged_model.pt"),
        key="mg_save_path",
    )

    if st.button("🔧 Собрать merged-модель", type="primary", use_container_width=True):
        Path(merged_save_path).parent.mkdir(parents=True, exist_ok=True)
        result = api_post("/build-merged-model", {
            "old_weights": old_weights,
            "new_weights": new_weights,
            "save_path": merged_save_path,
        })
        if "task_id" in result:
            st.session_state["build_merged_task_id"] = result["task_id"]
            st.rerun()

    if "build_merged_task_id" in st.session_state:
        status = api_get(f"/task/{st.session_state['build_merged_task_id']}")
        st.progress(min(1.0, max(0.0, status.get("progress", 0.0))))
        st.text(f"Сборка: {status.get('status')} — {status.get('message')}")
        if status.get("status") in ("done", "failed"):
            if status.get("status") == "done":
                st.success(f"✅ Модель собрана: `{merged_save_path}`")
            else:
                st.error(status.get("message"))
            if st.button("Очистить статус сборки", key="mg_clear_build"):
                del st.session_state["build_merged_task_id"]
                st.rerun()

    st.markdown("---")
    st.subheader("2. Тест merged-модели")

    merged_models_resp = api_get("/merged-models")
    merged_models = merged_models_resp.get("models", [])

    test_mode = st.radio("Режим теста", ["Merged (единая модель)", "Dual (две модели)"],
                          horizontal=True, key="mg_test_mode")

    if test_mode == "Merged (единая модель)":
        if not merged_models:
            st.info("Нет собранных merged_model.pt. Сначала выполни сборку выше.")
            st.stop()
        selected_merged = st.selectbox("Merged-модель (.pt)",
                                        options=merged_models,
                                        format_func=lambda x: x["name"],
                                        key="mg_sel_merged")
        merged_weights_path = selected_merged["path"]
        conf = st.slider("Confidence", 0.05, 0.95, 0.25, 0.05, key="mg_conf_merged")
        imgsz_t = st.selectbox("Размер", [416, 512, 640, 768], index=2, key="mg_imgsz_merged")

        uploaded = st.file_uploader("Картинка или видео", type=["jpg", "jpeg", "png", "mp4", "avi"],
                                     key="mg_upload_merged")
        if uploaded and st.button("▶️ Запустить тест (merged)", use_container_width=True):
            test_dir = Path("test_merged_uploads")
            test_dir.mkdir(exist_ok=True)
            in_path = test_dir / uploaded.name
            out_path = test_dir / f"result_{in_path.stem}{in_path.suffix}"
            in_path.write_bytes(uploaded.getbuffer())

            result = api_post("/test-merged-model", {
                "merged_weights": merged_weights_path,
                "input_path": str(in_path),
                "output_path": str(out_path),
                "conf": conf,
                "imgsz": imgsz_t,
            })
            if "task_id" in result:
                st.session_state["test_merged_task_id"] = result["task_id"]
                st.session_state["test_merged_out"] = str(out_path)
                st.rerun()

        if "test_merged_task_id" in st.session_state:
            status = api_get(f"/task/{st.session_state['test_merged_task_id']}")
            if status.get("status") == "done":
                st.success("✅ Готово!")
                out = st.session_state.get("test_merged_out", "")
                if out and Path(out).exists():
                    if Path(out).suffix.lower() in (".jpg", ".jpeg", ".png"):
                        st.image(out, width="stretch")
                    else:
                        st.video(out)
                if status.get("result"):
                    st.json(status["result"])
                if st.button("Очистить", key="mg_clear_test_merged"):
                    del st.session_state["test_merged_task_id"]
                    st.session_state.pop("test_merged_out", None)
                    st.rerun()
            elif status.get("status") == "failed":
                st.error(status.get("message"))
                if st.button("Сбросить", key="mg_reset_merged"):
                    del st.session_state["test_merged_task_id"]
                    st.rerun()
            else:
                st.text(f"Статус: {status.get('status')} — {status.get('message')}")
                time.sleep(2)
                st.rerun()

    else:  # Dual
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            d_old_proj = st.selectbox("Проект старой модели", projects_with_runs, key="dual_old_proj")
            d_runs_old = api_get(f"/training-runs/{d_old_proj}").get("runs", [])
            if not d_runs_old:
                st.warning("Нет best.pt")
                st.stop()
            d_old_run = st.selectbox("Запуск старой", [r["name"] for r in d_runs_old], key="dual_old_run")
            d_old_weights = next(r["weights_path"] for r in d_runs_old if r["name"] == d_old_run)
        with col_d2:
            d_new_proj = st.selectbox("Проект новой модели", projects_with_runs, key="dual_new_proj")
            d_runs_new = api_get(f"/training-runs/{d_new_proj}").get("runs", [])
            if not d_runs_new:
                st.warning("Нет best.pt")
                st.stop()
            d_new_run = st.selectbox("Запуск новой", [r["name"] for r in d_runs_new], key="dual_new_run")
            d_new_weights = next(r["weights_path"] for r in d_runs_new if r["name"] == d_new_run)

        d_conf = st.slider("Confidence", 0.05, 0.95, 0.25, 0.05, key="dual_conf")
        d_dedup = st.checkbox("Cross-model IoU дедупликация (страховка)", value=False, key="dual_dedup")

        d_uploaded = st.file_uploader("Картинка или видео", type=["jpg", "jpeg", "png", "mp4", "avi"],
                                       key="dual_upload")
        if d_uploaded and st.button("▶️ Запустить dual-тест", use_container_width=True):
            test_dir = Path("test_dual_uploads")
            test_dir.mkdir(exist_ok=True)
            d_in = test_dir / d_uploaded.name
            d_out = test_dir / f"dual_result_{d_in.stem}{d_in.suffix}"
            d_in.write_bytes(d_uploaded.getbuffer())

            result = api_post("/test-model-dual", {
                "weights_old": d_old_weights,
                "weights_new": d_new_weights,
                "input_path": str(d_in),
                "output_path": str(d_out),
                "conf": d_conf,
                "cross_model_dedup": d_dedup,
            })
            if "task_id" in result:
                st.session_state["test_dual_task_id"] = result["task_id"]
                st.session_state["test_dual_out"] = str(d_out)
                st.rerun()

        if "test_dual_task_id" in st.session_state:
            status = api_get(f"/task/{st.session_state['test_dual_task_id']}")
            if status.get("status") == "done":
                st.success("✅ Готово!")
                d_out = st.session_state.get("test_dual_out", "")
                if d_out and Path(d_out).exists():
                    if Path(d_out).suffix.lower() in (".jpg", ".jpeg", ".png"):
                        st.image(d_out, width="stretch")
                    else:
                        st.video(d_out)
                if status.get("result"):
                    st.json(status["result"])
                if st.button("Очистить", key="dual_clear"):
                    del st.session_state["test_dual_task_id"]
                    st.session_state.pop("test_dual_out", None)
                    st.rerun()
            elif status.get("status") == "failed":
                st.error(status.get("message"))
                if st.button("Сбросить", key="dual_reset"):
                    del st.session_state["test_dual_task_id"]
                    st.rerun()
            else:
                st.text(f"Статус: {status.get('status')} — {status.get('message')}")
                time.sleep(2)
                st.rerun()
