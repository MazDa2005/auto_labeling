"""Use existing YOLO annotations as SAM3 prompts in a separate review project."""
import argparse
import json
import math
import shutil
import subprocess
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image
import yaml

from config.paths import PIPELINE_CONFIG, manual_annotation_id, project_path, resolve_classes_file
from pipeline.batch_label import get_python_cmd, load_stages, run_stage_batch, stage_command
from pipeline.teachers.pipeline_utils import get_class_names, list_images, merge_new_detections


def original_detections(text, names, size):
    width, height = size
    result = []
    for line in text.splitlines():
        if not line.strip():
            continue
        index, *values = line.split()
        index = int(index)
        if not 0 <= index < len(names):
            raise ValueError(f"Unknown source class: {index}")
        values = list(map(float, values))
        if not all(map(math.isfinite, values)):
            raise ValueError("Non-finite YOLO coordinates")
        polygon = None
        if len(values) == 4:
            cx, cy, w, h = values
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        elif len(values) >= 6 and len(values) % 2 == 0:
            xs, ys = values[::2], values[1::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            polygon = [[min(width, max(0, x * width)), min(height, max(0, y * height))]
                       for x, y in zip(xs, ys)]
        else:
            raise ValueError("Invalid YOLO annotation row")
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(1, x2), min(1, y2)
        if x1 >= x2 or y1 >= y2:
            raise ValueError("Degenerate YOLO annotation")
        detection = {"class": names[index], "bbox": [x1 * width, y1 * height, x2 * width, y2 * height],
                     "confidence": None, "source": "original_yolo"}
        if polygon is not None:
            detection["polygon"] = polygon
        result.append(detection)
    return result


def read_zip_label(archive, members, stem):
    return archive.read(members[stem]).decode("utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Existing project with frames/")
    parser.add_argument("--output", required=True, help="New review project")
    parser.add_argument("--classes-file", required=True)
    parser.add_argument("--detect", required=True,
                        help="Comma-separated classes to search for, or 'none' for original labels only")
    parser.add_argument("--fire-zip", type=Path, help="Read original FIRE labels directly from the ZIP")
    parser.add_argument("--limit", type=int, default=150, help="0 processes all eligible frames")
    parser.add_argument("--include-checked", action="store_true", help="Include frames already in the source clean queue")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be zero or positive")
    source, output = project_path(args.source), project_path(args.output)
    if output.exists():
        parser.error(f"Output project already exists: {output}")
    classes_file = resolve_classes_file(args.classes_file, args.source)
    names = get_class_names(str(classes_file))
    detect = [] if args.detect == "none" else [name.strip() for name in args.detect.split(",")]
    if args.fire_zip:
        source_names = ["fire"]
    else:
        source_config = (source / "source_classes.yaml").read_text(encoding="utf-8-sig")
        source_names = yaml.safe_load(source_config)["names"]
    if not set(detect + source_names).issubset(names):
        parser.error("A requested class is missing from the class config")
    stages = load_stages(str(PIPELINE_CONFIG))
    detectors = [stage for stage in stages if stage["type"] == "detect"]
    refine = next(stage for stage in stages if stage["type"] == "refine")
    qc = next(stage for stage in stages if stage["type"] == "qc")
    if detect and not detectors:
        parser.error("No enabled detection stages")
    clean = source / "ann" / "clean"
    images = [p for p in list_images(str(source / "frames"))
              if args.include_checked or (
                  not (clean / f"{p.stem}.json").exists()
                  and not (clean / f"{manual_annotation_id(p.name)}.json").exists())]
    if args.limit:
        images = images[:args.limit]
    if not images or len({p.stem for p in images}) != len(images):
        parser.error("No eligible images or duplicate image stems")

    with TemporaryDirectory(prefix="bbox-refine-") as temp:
        work = Path(temp)
        seeds = {}
        seed_errors = {}
        if args.fire_zip:
            with ZipFile(args.fire_zip) as archive:
                members = {}
                for member in archive.namelist():
                    if "/labels/" in member and member.endswith(".txt"):
                        stem = Path(member).stem
                        if stem in members:
                            parser.error(f"Duplicate label stem in ZIP: {stem}")
                        members[stem] = member
                load_seeds(images, source_names, partial(read_zip_label, archive, members), seeds, seed_errors)
        else:
            labels = source / "original_yolo_labels"
            load_seeds(images, source_names, lambda stem: (labels / f"{stem}.txt").read_text(
                encoding="utf-8-sig"), seeds, seed_errors)
        if seed_errors:
            print(f"Invalid source rows: {sum(map(len, seed_errors.values()))} "
                  f"in {len(seed_errors)} frames; these frames will be sent to review", flush=True)

        frames = output / "frames"
        output.mkdir()
        frames.mkdir()
        for image in images:
            shutil.copyfile(image, frames / image.name)
        (output / ".class-config").write_text(classes_file.relative_to(Path.cwd()).as_posix() + "\n",
                                             encoding="utf-8")
        original_boxes = work / "original-boxes"
        original_boxes.mkdir()
        original_masks, original_refined = work / "original-masks", work / "original-refined"
        for image in images:
            write_record(original_boxes, image.stem, {
                "image": str(frames / image.name),
                "detections": [det for det in seeds[image.stem] if "polygon" not in det],
            })
        print("Phase 1: segmenting original boxes", flush=True)
        refine_boxes(refine, frames, original_boxes, original_masks, original_refined, classes_file)

        missing = {stem: set(detect) - {det["class"] for det in items}
                   for stem, items in seeds.items()}
        requested = [name for name in detect if any(name in values for values in missing.values())]
        search_frames = work / "search-frames"
        search_frames.mkdir()
        for image in images:
            if missing[image.stem]:
                stage_image(frames / image.name, search_frames / image.name)

        print("Phase 2: detecting classes absent from original annotations", flush=True)
        detector_dirs = []
        for stage in detectors if requested else []:
            stage_dir = work / stage["name"]
            run_stage_batch(stage, str(search_frames), str(stage_dir),
                            ["--classes", ",".join(requested), "--classes-file", str(classes_file)])
            detector_dirs.append(stage_dir)

        candidates, candidate_frames = work / "candidates", work / "candidate-frames"
        candidates.mkdir()
        candidate_frames.mkdir()
        errors_by_image = {}
        for image in images:
            eligible = missing[image.stem]
            if not eligible:
                continue
            found, errors = [], []
            for directory in detector_dirs:
                path = directory / f"{image.stem}.json"
                if not path.is_file():
                    errors.append(f"{directory.name}: missing result")
                    continue
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("error"):
                    errors.append(f"{directory.name}: {data['error']}")
                found = merge_new_detections(found, [det for det in data.get("detections", [])
                                                     if det["class"] in eligible])
            errors_by_image[image.stem] = errors
            if found:
                stage_image(frames / image.name, candidate_frames / image.name)
                write_record(candidates, image.stem, {
                    "image": str(frames / image.name), "detections": found,
                })

        candidate_refined, candidate_masks = work / "candidate-refined", work / "candidate-masks"
        if any(candidate_frames.iterdir()):
            refine_boxes(refine, candidate_frames, candidates, candidate_masks, candidate_refined, classes_file)
        refined = work / "refined"
        refined.mkdir()
        for image in images:
            stem = image.stem
            data = json.loads((original_refined / f"{stem}.json").read_text(encoding="utf-8"))
            data["detections"].extend(det for det in seeds[stem] if "polygon" in det)
            errors = seed_errors.get(stem, []) + errors_by_image.get(stem, [])
            if (candidates / f"{stem}.json").is_file():
                extra_path = candidate_refined / f"{stem}.json"
                if extra_path.is_file():
                    extra = json.loads(extra_path.read_text(encoding="utf-8"))
                    data["detections"].extend(extra["detections"])
                    if extra.get("error"):
                        errors.append(extra["error"])
                else:
                    errors.append("SAM3: missing result for new detections")
            data["stage_errors"] = errors
            write_record(refined, stem, data)

        subprocess.run([*get_python_cmd(qc), *stage_command(qc["script"]),
                        "--annotations-dir", str(refined), "--output-dir", str(output / "ann"),
                        "--classes-file", str(classes_file)], check=True)
    print(f"Processed {len(images)} frames into project {args.output}")


def stage_image(source, target):
    try:
        target.symlink_to(source)
    except OSError:
        shutil.copyfile(source, target)


def write_record(directory, stem, data):
    (directory / f"{stem}.json").write_text(json.dumps(data), encoding="utf-8")


def refine_boxes(stage, frames, boxes, masks, refined, classes_file):
    run_stage_batch(stage, str(frames), str(refined),
                    ["--boxes-dir", str(boxes), "--masks-root", str(masks),
                     "--classes-file", str(classes_file)])


def load_seeds(images, names, read_label, seeds, seed_errors):
    for image in images:
        try:
            with Image.open(image) as data:
                size = data.size
            lines = read_label(image.stem).splitlines()
        except (OSError, KeyError, UnicodeError) as error:
            raise SystemExit(f"{image.name}: {error}") from error
        detections = []
        for line_number, line in enumerate(lines, start=1):
            try:
                detections.extend(original_detections(line, names, size))
            except ValueError as error:
                seed_errors.setdefault(image.stem, []).append(
                    f"Исходная разметка, строка {line_number}: {error}")
        seeds[image.stem] = detections


if __name__ == "__main__":
    main()
