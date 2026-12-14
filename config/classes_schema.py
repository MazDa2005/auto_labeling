"""Shared JSON class schema for the API, teacher models and YOLO export."""
import json
from pathlib import Path


def load_classes(path: str | Path, *, require_prompts: bool = False) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("Конфиг классов должен быть JSON-объектом")
    raw_classes = {key.strip(): value for key, value in data.items()}.get("classes")
    if not isinstance(raw_classes, list) or not raw_classes:
        raise ValueError("Добавьте хотя бы один объект в массив classes")

    classes = []
    names = set()
    for raw in raw_classes:
        if not isinstance(raw, dict):
            raise ValueError("Каждый класс должен быть JSON-объектом")
        item = {key.strip(): value for key, value in raw.items()}
        name = item.get("name")
        if not isinstance(name, str) or not name.strip() or name.strip() in names:
            raise ValueError("Имена классов должны быть непустыми и уникальными")
        item["name"] = name.strip()
        names.add(item["name"])
        index = item.get("index")
        if isinstance(index, str) and index.isdecimal():
            index = int(index)
        if type(index) is not int:
            raise ValueError(f"У класса {name} должен быть целочисленный index")
        item["index"] = index
        prompts = item.get("prompts", [])
        if not isinstance(prompts, list) or any(
            not isinstance(prompt, str) or not prompt.strip() for prompt in prompts
        ):
            raise ValueError(f"У класса {name} поле prompts должно быть списком непустых строк")
        if require_prompts and not prompts:
            raise ValueError(f"Добавьте prompts для класса {name}")
        item["prompts"] = [prompt.strip() for prompt in prompts]
        classes.append(item)

    classes.sort(key=lambda item: item["index"])
    if [item["index"] for item in classes] != list(range(len(classes))):
        raise ValueError("Индексы классов должны идти подряд с нуля")
    return classes


def names_and_colors(path: str | Path) -> tuple[list[str], dict[str, str]]:
    classes = load_classes(path)
    return (
        [item["name"] for item in classes],
        {item["name"]: item["color"] for item in classes if item.get("color")},
    )
