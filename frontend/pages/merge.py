from config.paths import project_path

from frontend.shared import (
    PROJECTS_DIR,
    default_classes_file,
    find_yolo_split_dir,
    get_projects,
    has_yolo_dataset,
    list_class_files,
    load_class_colors_from_file,
    load_class_names_from_file,
    random,
    shutil,
    st,
    yaml,
)


def render():
    st.title("📦 Объединение YOLO-датасетов")

    st.markdown("""
    Выберите несколько проектов, у которых уже выполнена конвертация в YOLO,
    чтобы объединить их в один датасет с **честным train/val сплитом**

    Итоговый датасет использует макет `train/images`, `train/labels`,
    `val/images`, `val/labels` (и `test/`, если задать долю test > 0).
    """)

    projects = get_projects()
    if not projects:
        st.warning("️ Нет проектов.")
        st.stop()

    # Проекты с готовым YOLO-датасетом — в ЛЮБОМ из двух макетов
    projects_with_dataset = [p for p in projects if has_yolo_dataset(p)]

    if len(projects_with_dataset) < 2:
        st.warning("⚠️ Для объединения нужно как минимум **2** проекта с готовым YOLO-датасетом. Сначала завершите конвертацию в соответствующих проектах.")
        st.stop()

    st.subheader("1. Выберите исходные проекты")
    selected_projects = st.multiselect(
        "Проекты для объединения",
        options=projects_with_dataset,
        help="Берутся ВСЕ картинки (train+val) каждого проекта — дальше пересобираются в новый честный сплит",
    )
    available_classes_files = sorted(
        list_class_files()
    )

    if not available_classes_files:
        available_classes_files = [str(default_classes_file())]

    default_index = 0
    if str(default_classes_file()) in available_classes_files:
        default_index = available_classes_files.index(str(default_classes_file()))

    classes_file_for_yaml = st.selectbox(
        "Файл классов для итогового data.yaml",
        available_classes_files,
        index=default_index,
        help="Из него берутся names и colors для объединённого датасета"
    )
    st.subheader("2. Имя нового проекта")
    new_project_name = st.text_input("Введите имя для объединенного проекта", "merged_dataset")
    try:
        new_project_dir = project_path(new_project_name)
    except ValueError as error:
        st.error(str(error))
        return

    st.subheader("3. Доли val / test")
    col_val, col_test = st.columns(2)
    with col_val:
        val_ratio = st.slider("Доля val", 0.05, 0.5, 0.2, 0.05)
    with col_test:
        test_ratio = st.slider("Доля test (0 — без test-сплита)", 0.0, 0.3, 0.0, 0.05)

    ratio_ok = (val_ratio + test_ratio) < 0.9
    if not ratio_ok:
        st.error("val + test слишком большие — на train почти ничего не останется.")

    if new_project_dir.exists():
        st.error(f" Проект с именем '{new_project_name}' уже существует! Выберите другое имя.")
        can_merge = False
    elif not new_project_name.strip():
        st.error("Имя проекта не может быть пустым.")
        can_merge = False
    elif len(selected_projects) < 2:
        st.warning("️Выберите минимум 2 проекта для объединения.")
        can_merge = False
    else:
        can_merge = ratio_ok

    if st.button(" Объединить датасеты", width="stretch", disabled=not can_merge):
        with st.spinner("Объединение датасетов... Это может занять некоторое время."):
            try:

                names = load_class_names_from_file(classes_file_for_yaml)
                colors = load_class_colors_from_file(classes_file_for_yaml)
                for project in selected_projects:
                    data_yaml = project_path(project) / "dataset_yolo" / "data.yaml"
                    if load_class_names_from_file(str(data_yaml)) != names:
                        st.error(f"У проекта {project} отличается список или порядок классов")
                        st.stop()

                all_pairs = []  # (image_path, label_path_or_None, project_name)
                for proj in selected_projects:
                    src_dataset = PROJECTS_DIR / proj / "dataset_yolo"
                    for split in ("train", "val", "test"):
                        src_images, src_labels = find_yolo_split_dir(src_dataset, split)
                        if src_images is None:
                            continue
                        for img_path in sorted(src_images.iterdir()):
                            if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                                continue
                            label_path = src_labels / f"{img_path.stem}.txt" if src_labels else None
                            all_pairs.append((img_path, label_path if label_path and label_path.is_file() else None, proj))

                if not all_pairs:
                    st.error(" Не найдено ни одной картинки в выбранных проектах.")
                    st.stop()

                random.seed(42)
                shuffled = all_pairs.copy()
                random.shuffle(shuffled)

                total = len(shuffled)
                n_val = max(1, int(total * val_ratio))
                n_test = int(total * test_ratio)
                n_train = total - n_val - n_test

                train_pairs = shuffled[:n_train]
                val_pairs = shuffled[n_train:n_train + n_val]
                test_pairs = shuffled[n_train + n_val:]

                splits = {"train": train_pairs, "val": val_pairs}
                if test_pairs:
                    splits["test"] = test_pairs

                new_dataset_dir = new_project_dir / "dataset_yolo"
                progress_bar = st.progress(0)
                total_copied = 0
                total_labels = 0
                total_to_copy = sum(len(v) for v in splits.values())

                for split_name, pairs in splits.items():
                    images_out = new_dataset_dir / split_name / "images"
                    labels_out = new_dataset_dir / split_name / "labels"
                    images_out.mkdir(parents=True, exist_ok=True)
                    labels_out.mkdir(parents=True, exist_ok=True)

                    for img_path, label_path, proj in pairs:
                        # Префикс именем проекта — чтобы избежать коллизий имён
                        new_stem = f"{proj}_{img_path.stem}"

                        shutil.copy(img_path, images_out / f"{new_stem}{img_path.suffix}")
                        total_copied += 1

                        if label_path is not None:
                            shutil.copy(label_path, labels_out / f"{new_stem}.txt")
                            total_labels += 1
                        else:

                            (labels_out / f"{new_stem}.txt").touch()

                        if total_to_copy:
                            progress_bar.progress(min(1.0, total_copied / total_to_copy))

                # 4. data.yaml под новый макет + цвета
                data_yaml = {
                    "path": str(new_dataset_dir.resolve()),
                    "train": "train/images",
                    "val": "val/images",
                    "nc": len(names),
                    "names": names,
                }

                if colors:
                    data_yaml["colors"] = colors

                if "test" in splits:
                    data_yaml["test"] = "test/images"

                with open(new_dataset_dir / "data.yaml", "w", encoding="utf-8") as f:
                    yaml.dump(data_yaml, f, allow_unicode=True, sort_keys=False)

                st.success(f" Датасеты успешно объединены в проект: **{new_project_name}**!")
                split_summary = f"train={len(train_pairs)}, val={len(val_pairs)}"
                if test_pairs:
                    split_summary += f", test={len(test_pairs)}"
                st.markdown(f"""
                **Статистика объединения:**
                - Изображений скопировано: **{total_copied}** ({split_summary})
                - Файлов аннотаций скопировано: **{total_labels}**
                - Путь к новому датасету: `{new_dataset_dir}`
                """)

                zip_path = new_dataset_dir / f"{new_project_name}_merged.zip"
                with st.spinner("Создание ZIP-архива..."):
                    shutil.make_archive(str(zip_path.with_suffix("")), 'zip', new_dataset_dir)

                with open(zip_path, "rb") as f:
                    st.download_button(
                        "📥 Скачать объединенный YOLO-датасет",
                        data=f.read(),
                        file_name=f"{new_project_name}_merged.zip",
                        mime="application/zip"
                    )

            except Exception as e:
                st.error(f" Произошла ошибка при объединении: {str(e)}")
