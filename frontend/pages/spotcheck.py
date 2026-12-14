from frontend.shared import (
    PROJECTS_DIR,
    Path,
    find_original_image,
    get_projects,
    json,
    load_class_colors,
    random,
    shutil,
    st,
)


def render():
    CLASS_COLORS = load_class_colors()
    st.title("Spot Check — контроль качества пайплайна")

    st.markdown("""
    **Spot Check** — проверка случайных кадров из `clean/` для контроля качества пайплайна.
    Цель: убедиться, что детектор и QC-фильтр правильно отработали.
    Если найдена ошибка — кадр возвращается в `review/` для исправления.
    """)

    projects = get_projects()
    if not projects:
        st.warning("⚠️ Нет проектов.")
        st.stop()

    selected_project = st.selectbox("Выберите проект", projects)
    project_dir = PROJECTS_DIR / selected_project

    # Работаем с clean/, а не с review/
    clean_dir = project_dir / "ann" / "clean"
    review_dir = project_dir / "ann" / "review"

    if not clean_dir.exists():
        st.warning("⚠️ Папка clean/ не найдена. Сначала запустите пайплайн и QC-фильтр.")
        st.stop()

    clean_files = sorted([f for f in clean_dir.glob("*.json") if not f.name.startswith("_")])

    if not clean_files:
        st.info("⚠️ В clean/ нет файлов для проверки.")
        st.stop()

    col_sample, col_count = st.columns([2, 1])
    with col_sample:
        sample_percent = st.slider(
            "Размер выборки (% от всех файлов)",
            min_value=5,
            max_value=100,
            value=20,
            step=5,
            format="%d%%",
        )
        sample_size = max(1, int(len(clean_files) * sample_percent / 100))
        st.caption(f"🎯 Это **{sample_size}** кадров из {len(clean_files)}")

    with col_count:
        st.metric("Всего в clean/", len(clean_files))

    # Инициализация сессии
    if "spotcheck_files" not in st.session_state or st.session_state.get("spotcheck_project") != selected_project:
        st.session_state.spotcheck_files = random.sample(clean_files, min(sample_size, len(clean_files)))
        st.session_state.spotcheck_index = 0
        st.session_state.spotcheck_project = selected_project
        st.session_state.spotcheck_ok = 0
        st.session_state.spotcheck_errors = 0
        st.session_state.spotcheck_active = False

    # Кнопка запуска
    if not st.session_state.spotcheck_active:
        if st.button("Начать Spot Check", width="stretch", type="primary"):
            st.session_state.spotcheck_files = random.sample(clean_files, min(sample_size, len(clean_files)))
            st.session_state.spotcheck_index = 0
            st.session_state.spotcheck_ok = 0
            st.session_state.spotcheck_errors = 0
            st.session_state.spotcheck_active = True
            st.rerun()
    else:
        # Статистика проверки в сайдбаре
        total_checked = st.session_state.spotcheck_ok + st.session_state.spotcheck_errors
        st.sidebar.markdown("---")
        st.sidebar.subheader("📊 Прогресс Spot Check")
        st.sidebar.metric("Проверено", total_checked)
        st.sidebar.metric("✅ ОК", st.session_state.spotcheck_ok)
        st.sidebar.metric("❌ Ошибок", st.session_state.spotcheck_errors)
        if total_checked > 0:
            quality = st.session_state.spotcheck_ok / total_checked * 100
            st.sidebar.metric("Качество", f"{quality:.0f}%")

        # Текущий файл для проверки
        if st.session_state.spotcheck_index < len(st.session_state.spotcheck_files):
            current_file = st.session_state.spotcheck_files[st.session_state.spotcheck_index]
            stem = current_file.stem

            with open(current_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            detections = data.get("detections", [])

            # Переключатель вида (из старого UI)
            view_mode = st.radio(
                "Показать",
                ["🖍️ Аннотированная", "🖼️ Оригинал"],
                horizontal=True,
                key="spotcheck_view_mode",
            )

            if view_mode == "🖍️ Аннотированная":
                image_path = clean_dir / f"{stem}_annotated.jpg"
                if not image_path.exists():
                    image_path = find_original_image(stem, selected_project)
            else:
                image_path = find_original_image(stem, selected_project)

            col_img, col_det = st.columns([1.5, 1])

            with col_img:
                if image_path and image_path.exists():
                    st.image(str(image_path), width="stretch")
                    st.caption(f"{stem}")
                else:
                    st.error("❌ Картинка не найдена!")

            # Функция для сохранения изменений в детекциях (микро-правки во время spot check)
            def _write_spotcheck_annotations():
                with open(current_file, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)

            def _accept_det(det_idx: int):
                detections[det_idx]["qc_bucket"] = "accepted"
                detections[det_idx]["qc_reason"] = "принята в spot check"
                _write_spotcheck_annotations()
                st.rerun()

            def _reject_det(det_idx: int):
                det = detections[det_idx]
                det["qc_bucket"] = "rejected"
                det["qc_reason"] = "отклонена в spot check"
                mask_path = det.get("mask_path")
                if mask_path and Path(mask_path).exists():
                    Path(mask_path).unlink()
                _write_spotcheck_annotations()
                st.rerun()

            with col_det:
                st.subheader("Детекции")

                with st.container(height=400, border=True):
                    for idx, det in enumerate(detections):
                        bucket = det.get("qc_bucket", "accepted")
                        cls = det["class"]
                        conf = det.get("confidence", 0)

                        if bucket == "accepted":
                            emoji = "✅"
                            conf_color = "green"
                        elif bucket == "needs_review":
                            emoji = "⚠️"
                            conf_color = "orange"
                        else:
                            emoji = "❌"
                            conf_color = "red"

                        cls_color = CLASS_COLORS.get(cls, "#808080")

                        info_col, accept_col, reject_col = st.columns([4, 1, 1])

                        with info_col:
                            st.markdown(f"**{emoji} [{idx}] {cls}**")
                            st.markdown(f":{conf_color}[{conf:.2f}]")
                            st.markdown(
                                f"<div style='width:24px;height:24px;background:{cls_color};border:2px solid #333;border-radius:3px;display:inline-block;margin:2px 0'></div>",
                                unsafe_allow_html=True,
                            )

                        with accept_col:
                            st.button("✅", key=f"spot_acc_{stem}_{idx}",
                                     disabled=bucket == "accepted",
                                     on_click=_accept_det, args=(idx,))

                        with reject_col:
                            st.button("❌", key=f"spot_rej_{stem}_{idx}",
                                     disabled=bucket == "rejected",
                                     on_click=_reject_det, args=(idx,))

                        st.divider()

                st.markdown(f"**Всего детекций:** {len(detections)}")

            st.markdown("---")
            st.subheader("Оценка качества пайплайна")

            # Вспомогательная функция для переноса в review
            def _move_to_review():
                review_dir.mkdir(parents=True, exist_ok=True)
                (review_dir / "masks").mkdir(parents=True, exist_ok=True)

                # Перемещаем JSON
                if current_file.exists():
                    shutil.move(str(current_file), str(review_dir / current_file.name))
                # Перемещаем картинку
                ann_src = clean_dir / f"{stem}_annotated.jpg"
                if ann_src.exists():
                    shutil.move(str(ann_src), str(review_dir / ann_src.name))
                # Перемещаем маски
                src_masks = clean_dir / "masks"
                dst_masks = review_dir / "masks"
                if src_masks.exists():
                    for mask in src_masks.glob(f"{stem}_*"):
                        shutil.move(str(mask), str(dst_masks / mask.name))

                # Обновляем статус и mask_path внутри файла
                review_json_path = review_dir / f"{stem}.json"
                if review_json_path.exists():
                    with open(review_json_path, "r", encoding="utf-8") as f:
                        review_data = json.load(f)
                    for det in review_data.get("detections", []):
                        det["qc_bucket"] = "needs_review"
                        det["qc_reason"] = "возврат из spot check: ошибка пайплайна"
                        # mask_path мог указывать на clean/masks — обновляем на review/masks
                        mp = det.get("mask_path")
                        if mp and not Path(mp).exists():
                            cand = dst_masks / Path(mp).name
                            if cand.exists():
                                det["mask_path"] = str(cand.resolve())
                    with open(review_json_path, "w", encoding="utf-8") as f:
                        json.dump(review_data, f, indent=2, ensure_ascii=False)

            col_btn1, col_btn2, col_btn3 = st.columns(3)

            with col_btn1:
                if st.button("✅ Всё корректно", use_container_width=True, type="primary"):
                    st.session_state.spotcheck_ok += 1
                    st.session_state.spotcheck_index += 1
                    st.rerun()

            with col_btn2:
                if st.button("❌ Ошибка пайплайна", use_container_width=True):
                    st.session_state.spotcheck_errors += 1
                    _move_to_review()
                    st.success(f"⚠️ {stem} возвращён в review/")
                    st.session_state.spotcheck_index += 1
                    st.rerun()

            with col_btn3:
                if st.button("В полный review", use_container_width=True):
                    _move_to_review()
                    st.session_state.spotcheck_active = False
                    st.success(f"⚠️ {stem} перемещён в review/. Перейдите во вкладку 'Review' для исправления.")
                    st.rerun()

            st.caption(f"Кадр {st.session_state.spotcheck_index + 1} из {len(st.session_state.spotcheck_files)}")

        else:
            # Spot Check завершён
            total = st.session_state.spotcheck_ok + st.session_state.spotcheck_errors
            quality = st.session_state.spotcheck_ok / total * 100 if total > 0 else 0

            st.success("🎉 Spot Check завершён!")
            st.markdown(f"""
            ### Результаты:
            - **Проверено кадров:** {total}
            - **✅ Корректных:** {st.session_state.spotcheck_ok}
            - **❌ Ошибок пайплайна:** {st.session_state.spotcheck_errors}
            - **Качество пайплайна:** {quality:.1f}%
            """)

            if st.session_state.spotcheck_errors > 0:
                st.warning(f"Найдено {st.session_state.spotcheck_errors} кадров с ошибками. Они возвращены в review/ для исправления.")

            if st.button("🔄 Начать новый Spot Check", width="stretch"):
                st.session_state.spotcheck_active = False
                st.rerun()
