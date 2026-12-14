"""Canonical locations and compatibility lookups for project data."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
PROJECTS_DIR = ROOT / "projects"
CLASSES_DIR = CONFIG_DIR / "classes"
PIPELINE_CONFIG = CONFIG_DIR / "pipeline.yaml"
DEFAULT_CLASSES = CLASSES_DIR / "default.json"
EXAMPLE_CLASSES = CLASSES_DIR / "ppe.example.json"


def project_path(name: str, root: Path | None = None) -> Path:
    root = PROJECTS_DIR if root is None else root
    if not name or name.strip() != name or name in {".", ".."} or any(
        char in name for char in '/\\:<>|?*"'
    ) or name.endswith(".") or any(ord(char) < 32 for char in name):
        raise ValueError("Укажите имя проекта без пути")
    resolved_root = root.resolve()
    path = root / name
    if path.is_symlink() or path.resolve().parent != resolved_root:
        raise ValueError("Проект должен находиться в каталоге projects")
    return path


def project_names(root: Path | None = None) -> list[str]:
    root = PROJECTS_DIR if root is None else root
    if not root.is_dir():
        return []
    names = []
    for path in root.iterdir():
        if not path.is_dir() or path.name.startswith("."):
            continue
        try:
            project_path(path.name, root)
        except ValueError:
            continue
        names.append(path.name)
    return sorted(names)


def project_classes_file(project: str) -> Path:
    return CLASSES_DIR / f"{project_path(project).name}.json"


def default_classes_file(project: str | None = None) -> Path:
    candidates = []
    if project:
        candidates.extend((project_classes_file(project), project_path(project) / "classes.json"))
    candidates.extend((DEFAULT_CLASSES, CONFIG_DIR / "classes.json", ROOT / "classes.json", EXAMPLE_CLASSES))
    return next((path for path in candidates if path.is_file()), EXAMPLE_CLASSES)


def list_class_files(project: str | None = None) -> list[str]:
    candidates = [default_classes_file(project)]
    candidates.extend(sorted(CLASSES_DIR.glob("*.json")))
    for directory in (CONFIG_DIR, ROOT):
        candidates.extend(sorted(directory.glob("classes*.json")))
    if project:
        candidates.extend(sorted(project_path(project).glob("classes*.json")))
    return list(dict.fromkeys(str(path) for path in candidates if path.is_file()))


def resolve_classes_file(value: str | None = None, project: str | None = None) -> Path:
    if not value:
        return default_classes_file(project)
    requested = Path(value)
    if requested.is_absolute():
        candidates = [requested]
    else:
        candidates = [ROOT / requested, CLASSES_DIR / requested]
        if project:
            candidates.append(project_path(project) / requested)
        if requested == Path("classes.json"):
            candidates.insert(0, default_classes_file(project))
    for path in candidates:
        if path.is_file() and path.suffix.lower() == ".json":
            resolved = path.resolve()
            allowed = (CLASSES_DIR, CONFIG_DIR, ROOT, *([project_path(project)] if project else []))
            if resolved.parent in {directory.resolve() for directory in allowed}:
                return resolved
    raise ValueError("Файл классов не найден. Укажите JSON из config/classes/")


def find_yolo_split_dir(dataset_dir: Path, split: str) -> tuple[Path | None, Path | None]:
    """Read both legacy layouts. New exports always use <split>/images and labels."""
    splits = ("val", "valid") if split in {"val", "valid"} else (split,)
    for name in splits:
        for images, labels in (
            (dataset_dir / name / "images", dataset_dir / name / "labels"),
            (dataset_dir / "images" / name, dataset_dir / "labels" / name),
        ):
            if images.is_dir():
                return images, labels if labels.is_dir() else None
    return None, None
