from config.paths import project_path
from pathlib import Path

from frontend.shared import (
    st,
)


def render():
    st.title(" Загрузка видео или изображений")

    source_type = st.radio("Источник данных", ["Видео", "Готовые изображения"])

    project_name = st.text_input("Имя проекта", "my_project")
    try:
        project_dir = project_path(project_name)
    except ValueError as error:
        st.error(str(error))
        return

    if source_type == "Видео":
        uploaded_file = st.file_uploader("Загрузите видео", type=["mp4", "avi", "mov"])

        if uploaded_file:
            st.info(f" Загружен файл: {uploaded_file.name}")

            if st.button("Сохранить видео"):
                (project_dir / "frames").mkdir(parents=True, exist_ok=True)

                video_path = project_dir / "video.mp4"
                with open(video_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                st.success(f"✅ Видео сохранено в {video_path}")
                st.video(str(video_path))

    else:  # Готовые изображения
        uploaded_files = st.file_uploader(
            "Загрузите изображения",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True
        )

        if uploaded_files:
            st.info(f"Загружено файлов: {len(uploaded_files)}")

            if st.button("Сохранить изображения"):
                (project_dir / "frames").mkdir(parents=True, exist_ok=True)

                images_dir = project_dir / "frames"
                for file in uploaded_files:
                    with open(images_dir / Path(file.name.replace("\\", "/")).name, "wb") as f:
                        f.write(file.getbuffer())

                st.success(f"✅ Загружено {len(uploaded_files)} изображений в {images_dir}")

                st.image(str(images_dir / Path(uploaded_files[0].name.replace("\\", "/")).name), caption="Пример изображения")
