"""Auto-select CGTipNet ablation examples by absolute count error improvement."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys


def add_options(parser):
    parser.add_argument("--images", type=Path, required=True, help="JPEGImages directory")
    parser.add_argument("--gt", type=Path, required=True, help="PointAnnotations directory")
    parser.add_argument("--split", type=Path, required=True, help="One dataset's test or validation IDs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--radius", type=int, default=6)
    parser.add_argument("--device", default="cuda:0")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--scores-only", action="store_true")
    modes.add_argument("--render-only", action="store_true", help="Reuse selected.txt from --scores-only")


def tip_command(repo, checkpoint, args):
    return [sys.executable, str(repo / "infer.py"), "--checkpoint", str(checkpoint.resolve()),
            "--device", args.device]


def load_counts(path):
    result = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            key = row["image_id"] if "image_id" in row else Path(row["image"]).with_suffix("").as_posix()
            count = int(row["pred_count"] if "pred_count" in row else row["count"])
            if key in result or count < 0:
                raise ValueError(f"Invalid or duplicate count for {key}: {path}")
            result[key] = count
    return result


def read_ids(path):
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def read_points(path):
    points = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            x, y = map(float, line.split())
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"Invalid point in {path}")
            points.append((x, y))
    return points


def rank(ids, truth, predictions):
    rows = []
    for key in ids:
        gt = truth[key]
        errors = [abs(counts[key] - gt) for counts in predictions.values()]
        gap = statistics.median(errors[1:]) - errors[0]
        strongest_gap = min(errors[1:]) - errors[0]
        rows.append((key, gt, gap, strongest_gap, *[
            value for counts, error in zip(predictions.values(), errors)
            for value in (counts[key], error)
        ]))
    return sorted(rows, key=lambda row: (-row[2], -row[3], row[5], row[0]))


def workflow(args, commands):
    if min(args.top_k, args.radius) < 1:
        raise ValueError("top-k and radius must be positive")
    out = args.output.resolve()
    split = args.split.resolve()
    ids = read_ids(split)
    if not ids or len(ids) != len(set(ids)) or any(Path(key).name != key or key in (".", "..") for key in ids):
        raise ValueError("Expected unique, nonempty, flat image stems")
    images = args.images.resolve()
    image_index = {}
    for path in images.iterdir():
        if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"):
            if path.stem in image_index:
                raise ValueError(f"Duplicate image stem: {path.stem}")
            image_index[path.stem] = path
    if not set(ids).issubset(image_index):
        raise ValueError("The split includes IDs missing from the image directory")
    metadata = dict(images=str(images), gt=str(args.gt.resolve()), split=str(split),
                    split_ids=ids, commands=commands, top_k=args.top_k, radius=args.radius)
    config = out / "selection_config.json"

    def run(label, names, destination, score):
        base, image_flag, render_flags = commands[label]
        command = [*base, image_flag, str(images), "--split", str(names),
                   "--output", str(destination), "--radius", str(args.radius)]
        subprocess.run(command + (["--counts-only"] if score else render_flags),
                       cwd=Path(base[1]).parent, check=True)

    selected_file = out / "selected.txt"
    if args.render_only:
        if json.loads(config.read_text(encoding="utf-8")) != metadata:
            raise ValueError("Render options differ from the scoring run")
    else:
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise ValueError("Use a new or empty output directory")
        truth = {key: len(read_points(args.gt / (key + ".txt"))) for key in ids}
        predictions = {}
        for label in commands:
            destination = out / "counts" / label
            run(label, split, destination, True)
            counts = load_counts(destination / "counts.csv")
            if set(counts) != set(ids):
                raise ValueError(f"{label}: count CSV does not match split IDs")
            predictions[label] = counts
        rows = rank(ids, truth, predictions)
        with (out / "ranking.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_id", "gt_count", "advantage", "advantage_vs_best",
                             *[name + suffix for name in commands for suffix in ("_count", "_abs_error")]])
            writer.writerows(rows)
        selected = [row[0] for row in rows if row[2] > 0][:args.top_k]
        selected_file.write_text("".join(key + "\n" for key in selected), encoding="utf-8")
        config.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    selected = read_ids(selected_file)
    if args.scores_only or not selected:
        print(f"Selected {len(selected)} samples: {selected_file}")
        return
    if any(key not in ids for key in selected) or len(set(selected)) != len(selected):
        raise ValueError("Invalid IDs in selected.txt")
    figures = out / "figures"
    figures.mkdir(exist_ok=False)
    for label in commands:
        run(label, selected_file, figures / label, False)

    from PIL import Image, ImageDraw

    references = figures / "references"
    references.mkdir()
    for key in selected:
        with Image.open(image_index[key]) as source:
            image = source.convert("RGB")
        image.save(references / (key + "_input.png"))
        draw = ImageDraw.Draw(image)
        r = args.radius
        for x, y in read_points(args.gt / (key + ".txt")):
            draw.ellipse((x-r, y-r, x+r, y+r), fill="red", outline="white", width=max(1, round(r/5)))
        image.save(references / (key + "_gt.png"))
    print(f"Exported {len(selected)} samples: {figures}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--full-weights", required=True, type=Path)
    parser.add_argument("--without-tipfuse-weights", required=True, type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parent
    from checkpointing import load

    full = load(args.full_weights)["model_config"]
    ablated = load(args.without_tipfuse_weights)["model_config"]
    fields = ("context_detail", "directional_detail")
    if tuple(bool(full.get(k)) for k in fields) != (True, False) or tuple(bool(ablated.get(k)) for k in fields) != (False, False):
        parser.error("Use CGTipNet/TipFuse and SAH variant checkpoints respectively")
    if {k:v for k,v in full.items() if k != "context_detail"} != {k:v for k,v in ablated.items() if k != "context_detail"}:
        parser.error("The model configurations must otherwise match")
    workflow(args, {
        "cgtipnet": [tip_command(repo, args.full_weights, args), "--input", ["--paper"]],
        "without_tipfuse": [tip_command(repo, args.without_tipfuse_weights, args), "--input", ["--paper"]],
    })


if __name__ == "__main__":
    main()
