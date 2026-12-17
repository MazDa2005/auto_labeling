"""Move legacy class configurations into config/classes with a dry run by default."""
import argparse
from pathlib import Path
import shutil

from config.paths import ROOT


def migration_plan(root: Path):
    config = root / "config"
    classes = config / "classes"
    candidates = []
    for legacy in (root, config):
        for source in sorted(legacy.glob("classes*.json")):
            name = "default.json" if source.name == "classes.json" else source.name
            candidates.append((source, classes / name))
    for source in sorted((root / "projects").glob("*/classes.json")):
        candidates.append((source, classes / f"{source.parent.name}.json"))

    planned = {}
    moves = []
    conflicts = []
    archive = classes / ".migration-backup"
    for source, target in candidates:
        if source.is_symlink() or source.resolve().parent != source.parent or not source.is_file():
            raise ValueError(f"Ожидался обычный файл в проекте: {source}")
        if target.is_symlink() or (target.exists() and not target.is_file()):
            conflicts.append((source, target))
            continue
        existing = planned.get(target, target)
        if existing.is_file():
            if source.read_bytes() != existing.read_bytes():
                conflicts.append((source, target))
                continue
            target = archive / source.relative_to(root)
            if target.exists() or target.is_symlink():
                conflicts.append((source, target))
                continue
        planned[target] = source
        moves.append((source, target))
    return moves, conflicts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Move the files after checking all conflicts")
    args = parser.parse_args()
    root = ROOT.resolve()
    classes = root / "config" / "classes"
    if classes.is_symlink() or not classes.resolve().is_relative_to(root):
        raise SystemExit("config/classes должен находиться внутри репозитория")
    moves, conflicts = migration_plan(root)
    for source, target in moves:
        print(f"{source.relative_to(root)} -> {target.relative_to(root)}")
    if conflicts:
        for source, target in conflicts:
            print(f"Конфликт: {source.relative_to(root)} -> {target.relative_to(root)}")
        raise SystemExit("Файлы не перемещены. Сначала разрешите конфликты.")
    if not moves:
        print("Старые конфиги не найдены.")
        return
    if not args.apply:
        print("Предпросмотр. Для переноса используйте --apply.")
        return
    for source, target in moves:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink() or not target.parent.resolve().is_relative_to(classes.resolve()):
            raise SystemExit(f"Остановлено: проверьте путь назначения {target}")
        shutil.move(str(source), str(target))
    print(f"Перенесено файлов: {len(moves)}")


if __name__ == "__main__":
    main()
