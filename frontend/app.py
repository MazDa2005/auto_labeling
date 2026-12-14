import streamlit as st

from config.paths import CONFIG_DIR
from frontend.pages import (
    benchmark, convert, extract, merge, merge_projects, merged_model, pipeline,
    review, spotcheck, test, train, train_head, upload,
)
from frontend.shared import get_project_stats, get_projects, has_yolo_dataset, start_backend


def overview(pages):
    st.title("Авторазметка")
    st.caption("Проекты, проверка аннотаций и обучение моделей")

    projects = sorted(get_projects())
    pending = 0
    ready = 0
    rows = []
    for project in projects:
        stats = get_project_stats(project)
        has_dataset = has_yolo_dataset(project)
        pending += stats["review_count"]
        ready += has_dataset
        rows.append({
            "Проект": project,
            "Кадров на проверке": stats["review_count"],
            "Проверено": stats["clean_count"],
            "Датасет YOLO": "Готов" if has_dataset else "—",
        })

    for column, (label, value) in zip(st.columns(3), (
        ("Проекты", len(projects)), ("Кадры на проверке", pending), ("Датасеты YOLO", ready),
    )):
        column.metric(label, value, border=True)

    st.subheader("Проекты")
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.info("Добавьте видео или изображения, чтобы создать первый проект.")

    primary, secondary, third = st.columns(3)
    primary.page_link(pages["upload"], label="Добавить материалы", icon=":material/upload:")
    secondary.page_link(pages["review"], label="Проверить кадры", icon=":material/fact_check:")
    third.page_link(pages["train"], label="Обучить модель", icon=":material/model_training:")


def main():
    st.set_page_config(page_title="Авторазметка", page_icon=":material/label:", layout="wide")
    css = (CONFIG_DIR / "frontend.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

    pages = {
        "upload": st.Page(upload.render, title="Загрузка", url_path="upload", icon=":material/upload:"),
        "review": st.Page(review.render, title="Проверка кадров", url_path="review", icon=":material/fact_check:"),
        "train": st.Page(train.render, title="Обучение", url_path="train", icon=":material/model_training:"),
    }
    navigation = st.navigation({
        "": [st.Page(lambda: overview(pages), title="Обзор", default=True, icon=":material/dashboard:")],
        "Разметка": [
            pages["upload"],
            st.Page(extract.render, title="Извлечение кадров", url_path="extract"),
            st.Page(pipeline.render, title="Авторазметка", url_path="pipeline"),
            pages["review"],
            st.Page(spotcheck.render, title="Выборочный контроль", url_path="spot-check"),
        ],
        "Датасеты": [
            st.Page(convert.render, title="Экспорт в YOLO", url_path="export"),
            st.Page(merge_projects.render, title="Объединение проектов", url_path="merge-projects"),
            st.Page(merge.render, title="Объединение датасетов", url_path="merge-datasets"),
        ],
        "Модели": [
            pages["train"],
            st.Page(test.render, title="Проверка модели", url_path="test-model"),
            st.Page(benchmark.render, title="Бенчмарк", url_path="benchmark"),
            st.Page(train_head.render, title="Обучение новой головы", url_path="train-head"),
            st.Page(merged_model.render, title="Объединённая модель", url_path="merged-model"),
        ],
    })
    start_backend()
    navigation.run()
