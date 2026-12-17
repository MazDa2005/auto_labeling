"""Canonical locations and compatibility lookups for project data."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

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


def manual_annotation_id(filename: str) -> str:
    return "manual-" + sha256(filename.encode("utf-8")).hexdigest()[:24]


def project_classes_file(project: str) -> Path:
    return CLASSES_DIR / f"{project_path(project).name}.json"


def remember_project_classes(project: str, classes_file: Path) -> None:
    project_dir = project_path(project)
    relative = classes_file.resolve().relative_to(ROOT.resolve()).as_posix()
    association = project_dir / ".class-config"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=project_dir, delete=False) as file:
        temporary = Path(file.name)
        file.write(relative + "\n")
    try:
        temporary.replace(association)
    finally:
        temporary.unlink(missing_ok=True)


def remembered_project_classes(project_dir: Path) -> Path | None:
    association = project_dir / ".class-config"
    try:
        relative = Path(association.read_text(encoding="utf-8").strip())
        if relative.is_absolute() or ".." in relative.parts:
            return None
        path = (ROOT / relative).resolve()
    except (OSError, ValueError):
        return None
    allowed = (ROOT, CONFIG_DIR, CLASSES_DIR, project_dir)
    if path.suffix.lower() == ".json" and path.parent in {directory.resolve() for directory in allowed} and path.is_file():
        return path
    return None


def default_classes_file(project: str | None = None) -> Path:
    candidates = []
    if project:
        directory = project_path(project)
        remembered = remembered_project_classes(directory)
        if remembered is not None:
            return remembered
        candidates.extend((project_classes_file(project), directory / "classes.json"))
    candidates.extend((DEFAULT_CLASSES, CLASSES_DIR / "classes.json", CONFIG_DIR / "classes.json", ROOT / "classes.json", EXAMPLE_CLASSES))
    return next((path for path in candidates if path.is_file()), EXAMPLE_CLASSES)


def list_class_files(project: str | None = None) -> list[str]:
    default = default_classes_file(project)
    canonical = sorted(CLASSES_DIR.glob("*.json"))
    legacy = [
        path
        for directory in (CONFIG_DIR, ROOT, *([project_path(project)] if project else []))
        for path in sorted(directory.glob("classes*.json"))
        if path.name != "classes.json" or default.parent != CLASSES_DIR
    ]
    files = {}
    for path in (default, *canonical, *legacy):
        if path.is_file():
            files.setdefault(path.name, str(path))
    return list(files.values())


def resolve_classes_file(value: str | None = None, project: str | None = None) -> Path:
    if not value:
        return default_classes_file(project)
    requested = Path(value)
    project_dir = project_path(project) if project else None
    if requested.is_absolute():
        candidates = [requested]
        if project_dir is not None and requested.parent == project_dir and requested.name == "classes.json":
            candidates.insert(0, project_classes_file(project))
        elif requested.parent in {ROOT, CONFIG_DIR} and requested.name.startswith("classes"):
            if requested.name == "classes.json":
                candidates.insert(0, default_classes_file())
            else:
                candidates.insert(0, CLASSES_DIR / requested.name)
    else:
        candidates = [CLASSES_DIR / requested, ROOT / requested]
        if project_dir is not None:
            candidates.append(project_dir / requested)
        if requested == Path("classes.json"):
            candidates.insert(0, default_classes_file(project))
    allowed = (CLASSES_DIR, CONFIG_DIR, ROOT, *([project_dir] if project_dir else []))
    allowed_roots = {directory.resolve() for directory in allowed}
    for path in candidates:
        if path.is_file() and path.suffix.lower() == ".json":
            resolved = path.resolve()
            if resolved.parent in allowed_roots:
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
