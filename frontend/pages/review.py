from frontend.shared import (
    PROJECTS_DIR,
    Path,
    find_annotated_image,
    find_original_image,
    get_project_stats,
    get_projects,
    get_review_files,
    json,
    load_class_colors,
    move_to_clean,
    st,
)


def render():
    CLASS_COLORS = load_class_colors()
    st.title("Ручная проверка детекций")

    projects = get_projects()
    if not projects:
        st.warning("Нет проектов.")
        st.stop()

    selected_project = st.selectbox("Выберите проект", projects)
    project_dir = PROJECTS_DIR / selected_project

    stats = get_project_stats(selected_project)

    st.sidebar.markdown("---")
    st.sidebar.subheader("Статистика проекта")

    if stats["total_images"] > 0:
        progress = stats["clean_count"] / stats["total_images"]
        st.sidebar.progress(progress, text=f"Проверено: {stats['clean_count']} из {stats['total_images']}")
    else:
        st.sidebar.info("Нет данных для отображения")

    st.sidebar.metric("📋 В review", stats["review_count"])
    st.sidebar.metric("✅ В clean", stats["clean_count"])
    st.sidebar.markdown("---")
    st.sidebar.metric("✅ Принято детекций", stats["accepted"])
    st.sidebar.metric("⚠️ На проверке", stats["needs_review"])
    st.sidebar.metric("❌ Отклонено", stats["rejected"])

    json_files = get_review_files(selected_project)

    if not json_files:
        st.success("Все детекции проверены!")
        st.stop()

    if "review_index" not in st.session_state:
        st.session_state.review_index = 0

    if st.session_state.review_index >= len(json_files):
        st.session_state.review_index = 0

    current_file = json_files[st.session_state.review_index]
    stem = current_file.stem

    with open(current_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    detections = data.get("detections", [])


    view_mode = st.radio(
        "Показать",
        ["Аннотированная", "Оригинал"],
        horizontal=True,
        key="review_view_mode",
    )

    if view_mode == "Аннотированная":
        image_path = find_annotated_image(stem, selected_project)
        if image_path is None:
            image_path = find_original_image(stem, selected_project)
            if image_path:
                st.info("Аннотированная версия не найдена, показан оригинал")
    else:
        image_path = find_original_image(stem, selected_project)
        if image_path is None:
            st.warning("Оригинал не найден (frames/ отсутствует или файл удалён)")
            image_path = find_annotated_image(stem, selected_project)
    col_img, col_det = st.columns([1.5, 1])
    with col_img:
        if image_path:
            st.image(str(image_path), width="stretch")
            st.caption(f"📷 {stem}")
        else:
            st.error("❌ Картинка не найдена!")

    def _write_annotations():
        with open(current_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _accept(det_idx: int):
        detections[det_idx]["qc_bucket"] = "accepted"
        detections[det_idx]["qc_reason"] = "принята ручной проверкой"
        _write_annotations()

    def _reject(det_idx: int):
        det = detections[det_idx]
        det["qc_bucket"] = "rejected"
        det["qc_reason"] = "отклонена ручной проверкой"
        mask_path = det.get("mask_path")
        if mask_path and Path(mask_path).exists():
            Path(mask_path).unlink()
        _write_annotations()

    DETECTIONS_PANEL_HEIGHT = 400

    with col_det:
        st.subheader(" Детекции")

        with st.container(height=DETECTIONS_PANEL_HEIGHT, border=True):
            for idx, det in enumerate(detections):
                bucket = det.get("qc_bucket", "accepted")
                cls = det["class"]
                conf = det.get("confidence", 0)
                reason = det.get("qc_reason", "")

                if bucket == "accepted":
                    emoji = "✅"
                    conf_color = "green"
                elif bucket == "needs_review":
                    emoji = "⚠️"
                    conf_color = "orange"
                else:
                    emoji = "❌"
                    conf_color = "red"

                cls_color = CLASS_COLORS.get(cls, "#996161")

                info_col, accept_col, reject_col = st.columns([4, 1, 1])

                with info_col:
                    st.markdown(f"**{emoji} [{idx}] {cls}**")
                    st.markdown(f":{conf_color}[{conf:.2f}]")
                    if reason:
                        st.caption(f" {reason[:40]}{'...' if len(reason) > 40 else ''}")
                    st.markdown(
                        f"<div style='width:24px;height:24px;background:{cls_color};border:2px solid #333;border-radius:3px;display:inline-block;margin:2px 0'></div>",
                        unsafe_allow_html=True,
                    )

                with accept_col:
                    st.button(
                        "✅",
                        key=f"accept_{stem}_{idx}",
                        help="Принять",
                        disabled=bucket == "accepted",
                        on_click=_accept,
                        args=(idx,),
                    )

                with reject_col:
                    st.button(
                        "❌",
                        key=f"reject_{stem}_{idx}",
                        help="Отклонить",
                        disabled=bucket == "rejected",
                        on_click=_reject,
                        args=(idx,),
                    )

                st.divider()

        accepted = sum(1 for d in detections if d.get("qc_bucket") == "accepted")
        review = sum(1 for d in detections if d.get("qc_bucket") == "needs_review")
        rejected = sum(1 for d in detections if d.get("qc_bucket") == "rejected")

        st.markdown(f"**Итого:** ✅ {accepted} | ⚠️ {review} | ❌ {rejected}")

    st.markdown("---")
    col_nav1, col_nav2, col_nav3, col_nav4 = st.columns([1, 1, 1, 2])

    with col_nav1:
        st.caption(f" {st.session_state.review_index + 1}/{len(json_files)}")

    with col_nav2:
        if st.button("⬅️ Назад", disabled=st.session_state.review_index == 0, use_container_width=True):
            st.session_state.review_index -= 1
            st.rerun()

    with col_nav3:
        if st.button("Вперёд ➡️", disabled=st.session_state.review_index == len(json_files) - 1, use_container_width=True):
            st.session_state.review_index += 1
            st.rerun()

    with col_nav4:
        has_review = any(d.get("qc_bucket") == "needs_review" for d in detections)
        if st.button("✅ В clean", disabled=has_review, use_container_width=True):
            move_to_clean(stem, selected_project)
            st.success(f"✅ {stem} перенесен в clean/")
            st.rerun()
