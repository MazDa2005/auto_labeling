from frontend.shared import (
    api_get,
    api_post,
    get_projects,
    st,
    time,
)


def render():
    st.title("🧩 Объединение проектов (группы классов)")

    st.markdown("""
    Если разные группы классов гонялись как отдельные проекты (одни и те же кадры,
    но каждый проект — свой `classes.json` с подмножеством классов), эта страница
    сливает их `ann/clean/*.json` в один новый проект — по совпадению имени кадра.

    ⚠️ Берутся только кадры, которые прошли review (лежат в `clean/`) **во всех**
    выбранных проектах сразу.
    """)

    projects = get_projects()
    if len(projects) < 2:
        st.warning("⚠️ Нужно минимум 2 проекта.")
        st.stop()

    selected_projects = st.multiselect("Проекты-группы для объединения", options=projects)
    output_project = st.text_input("Имя нового проекта", "merged_groups")

    # Сделали поле опциональным с понятной подсказкой
    classes_file = st.text_input(
        "classes.json (опционально — если пусто, соберётся автоматически)",
        value="",
        help="Если оставить пустым, скрипт сам соберёт список классов из всех проектов"
    )

    if st.button(" Объединить проекты", width="stretch", disabled=len(selected_projects) < 2):
        with st.spinner("Объединение..."):
            result = api_post("/merge-projects", {
                "projects": selected_projects,
                "output_project": output_project,
                "classes_file": classes_file if classes_file.strip() else None,  # ← передаём None вместо пустой строки
            })
            if "task_id" in result:
                task_id = result["task_id"]
                status_text = st.empty()
                while True:
                    status = api_get(f"/task/{task_id}")
                    status_text.text(f"Статус: {status.get('status')} - {status.get('message')}")
                    if status.get("status") in ["done", "failed"]:
                        break
                    time.sleep(2)
                if status.get("status") == "done":
                    st.success(f"✅ {status.get('message')}. Теперь можно конвертировать проект «{output_project}» в YOLO.")
                else:
                    st.error(f"❌ {status.get('message')}")
