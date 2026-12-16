# Character Consistency QC Tool for Animated Video Frames

Task 0xa27676e0f18475098eeafa17a20fa207df6607eee9dbbc3d16a321a25ac8c48c. Full source, tests, original offline sample generator, sample input/output and README are inline below.

This is an aligned-region learning prototype, not a general character-identification model. One dependency: Pillow 13.0.0; no model weights, keys, paid API or GPU.

Results: 21 actual offline tests passed with zero DNS/outbound socket calls. The calibration-selected threshold is 0.80; corrected calibration and original development evaluation each scored 32/32, with zero false passes/flags. The initial evaluation was 28/32 (87.5%) and is retained. It was inspected during debugging, so no pristine-unseen or real-world accuracy claim is made.

Reconstruct the text files with the included unpack_submission.py, or save each File block using its filename. Install the one dependency if not already available, then run:

    python generate_samples.py
    python run_offline_tests.py
    python character_qc.py calibrate --frames examples/calibration/frames --config examples/config.json --labels examples/calibration/labels.json --output sample-output/calibration.json
    python character_qc.py check --frames examples/demo --config examples/config.json --threshold 0.80 --output sample-output/demo

The deterministic generator supplies every PNG/JPG reference and sample locally, including different poses, a different character and the same face with wrong costume colour. Sample labels, provenance and output are embedded. The optional zip additionally includes the already generated image bytes.

All project code and original art are MIT. Client acceptance and payment are not established by these local results. Independent semantic review and current platform gates are separate.

## File: character_qc.py
````python
"""Offline appearance QC for aligned, single-character animation frames.

One dependency: Pillow. No pretrained weights, network, accounts or credentials.
The face score describes an explicitly supplied image region, not biometric ID.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from PIL import Image, ImageOps

DEFAULT_REGIONS = {"face": [0.22, 0.05, 0.78, 0.43], "costume": [0.22, 0.43, 0.78, 0.90]}
DEFAULT_THRESHOLD = 0.80
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
FIELDS = ["frame", "best_character", "face_similarity", "costume_similarity", "score", "decision", "flagged", "reason"]
COSINES = [[math.cos((2 * x + 1) * u * math.pi / 64) for x in range(32)] for u in range(8)]

class QCError(ValueError):
    """Readable input/configuration error, with no secret values echoed."""

def finite_number(value, description):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise QCError(description + " must be a finite number")
    return float(value)

def threshold_value(value):
    value = finite_number(value, "threshold")
    if not 0 <= value <= 1:
        raise QCError("threshold must be between 0 and 1")
    return value

def read_json(path):
    def reject_constant(_):
        raise QCError("nonfinite JSON number")
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject_constant)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise QCError("cannot read a valid UTF-8 JSON file") from error

def load_image(path):
    path = Path(path)
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise QCError("image must be PNG or JPG/JPEG")
    try:
        with Image.open(path) as opened:
            if opened.width < 8 or opened.height < 8 or opened.width * opened.height > 16_000_000:
                raise QCError("image must be at least 8x8 and at most 16 million pixels")
            if opened.format not in {"PNG", "JPEG"}:
                raise QCError("image content must be PNG or JPEG")
            return ImageOps.exif_transpose(opened).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        if isinstance(error, QCError):
            raise
        raise QCError("image is missing, empty, corrupt or unreadable") from error

def validate_region(value):
    if not isinstance(value, list) or len(value) != 4:
        raise QCError("each region must be four normalised coordinates")
    left, top, right, bottom = [finite_number(v, "region coordinate") for v in value]
    if not 0 <= left < right <= 1 or not 0 <= top < bottom <= 1:
        raise QCError("region coordinates must satisfy 0 <= left < right <= 1 and 0 <= top < bottom <= 1")
    return left, top, right, bottom

@dataclass
class Feature:
    mean: tuple[float, float, float]
    histogram: tuple[float, ...]
    pattern_hash: int
    usable: bool
    texture_histogram: tuple[float, ...] = ()
    edge_density: float = 0.0

def embedding(image, region):
    left, top, right, bottom = validate_region(list(region))
    crop = image.crop((round(left * image.width), round(top * image.height), round(right * image.width), round(bottom * image.height))).resize((64, 64))
    pixels = list(crop.get_flattened_data())
    corners = [crop.getpixel(point) for point in [(0, 0), (63, 0), (0, 63), (63, 63)]]
    background = tuple(sorted(colour[channel] for colour in corners)[1] for channel in range(3))
    # Background subtraction inside a user-supplied ROI, not a face detector.
    mask = [sum((colour[c] - background[c]) ** 2 for c in range(3)) > 25 ** 2 for colour in pixels]
    foreground = [colour for colour, keep in zip(pixels, mask) if keep]
    if len(foreground) < 0.08 * len(pixels):
        return Feature((0, 0, 0), (0,) * 24, 0, False)
    mean = tuple(sum(colour[c] for colour in foreground) / len(foreground) for c in range(3))
    histogram = [0.0] * 24
    for colour in foreground:
        for channel in range(3):
            histogram[channel * 8 + min(7, colour[channel] // 32)] += 1 / len(foreground)
    points = [(i % 64, i // 64) for i, keep in enumerate(mask) if keep]
    bounds = (min(x for x, _ in points), min(y for _, y in points), max(x for x, _ in points) + 1, max(y for _, y in points) + 1)
    grey = list(crop.crop(bounds).convert("L").resize((32, 32)).get_flattened_data())
    rows = [[sum(grey[y * 32 + x] * COSINES[u][x] for x in range(32)) for y in range(32)] for u in range(8)]
    coefficients = [round(sum(rows[u][y] * COSINES[v][y] for y in range(32)), 6) for v in range(8) for u in range(8) if (u, v) != (0, 0)]
    median = sorted(coefficients)[len(coefficients) // 2]
    pattern_hash = sum((value > median) << i for i, value in enumerate(coefficients))
    luminance = [0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2] for p in pixels]
    orientations = [0.0] * 8
    eligible = edges = 0
    for y in range(1, 63):
        for x in range(1, 63):
            i = y * 64 + x
            if not all(mask[j] for j in [i, i - 1, i + 1, i - 64, i + 64]):
                continue
            eligible += 1
            dx, dy = luminance[i + 1] - luminance[i - 1], luminance[i + 64] - luminance[i - 64]
            magnitude = math.hypot(dx, dy)
            if magnitude >= 8:
                edges += 1
                bucket = min(7, int((math.atan2(dy, dx) % math.pi) / math.pi * 8))
                orientations[bucket] += magnitude
    total = sum(orientations)
    texture = tuple((0.5 * orientations[i] + 0.25 * orientations[(i - 1) % 8] + 0.25 * orientations[(i + 1) % 8]) / total if total else 0.0 for i in range(8))
    return Feature(mean, tuple(histogram), pattern_hash, True, texture, edges / eligible if eligible else 0.0)

def texture_similarity(first, second):
    if not first.usable or not second.usable:
        return 0.0
    if first.edge_density == second.edge_density == 0:
        return 1.0
    affinity = sum(math.sqrt(a * b) for a, b in zip(first.texture_histogram, second.texture_histogram))
    density = max(0.0, 1 - abs(first.edge_density - second.edge_density) / max(first.edge_density, second.edge_density, 0.05))
    return min(1.0, 0.7 * affinity + 0.3 * density)

def similarities(first, second):
    if not first.usable or not second.usable:
        return 0.0, 0.0
    rms = math.sqrt(sum((a - b) ** 2 for a, b in zip(first.mean, second.mean)) / 3)
    mean_similarity = max(0.0, 1 - rms / 128)
    histogram_similarity = sum(math.sqrt(a * b) for a, b in zip(first.histogram, second.histogram)) / 3
    colour = min(1.0, 0.6 * mean_similarity + 0.4 * histogram_similarity)
    pattern = 1 - (first.pattern_hash ^ second.pattern_hash).bit_count() / 63
    return colour, pattern

class Matcher:
    def __init__(self, config_path):
        config_path = Path(config_path)
        config = read_json(config_path)
        if isinstance(config, dict) and config and all(isinstance(v, str) for v in config.values()):
            config = {"references": config}
        if not isinstance(config, dict):
            raise QCError("config must contain a reference map")
        if set(config) - {"references", "regions", "threshold", "review_frames", "expected_character"}:
            raise QCError("unrecognised configuration fields")
        references = config.get("references")
        if not isinstance(references, dict) or not references:
            raise QCError("empty or missing reference map")
        if any(not isinstance(name, str) or not name.strip() or not isinstance(path, str) or not path.strip() for name, path in references.items()):
            raise QCError("reference names and filenames must be nonempty strings")
        regions = config.get("regions", DEFAULT_REGIONS)
        if not isinstance(regions, dict) or set(regions) != {"face", "costume"}:
            raise QCError("regions must contain face and costume")
        self.regions = {key: validate_region(value) for key, value in regions.items()}
        self.threshold = threshold_value(config.get("threshold", DEFAULT_THRESHOLD))
        self.review_frames = config.get("review_frames", {})
        if not isinstance(self.review_frames, dict) or any(not isinstance(k, str) or not isinstance(v, list) or not v or any(not isinstance(note, str) or not note.strip() for note in v) for k, v in self.review_frames.items()):
            raise QCError("review_frames must map filenames to nonempty lists of review reasons")
        self.expected_character = config.get("expected_character")
        if self.expected_character is not None and self.expected_character not in references:
            raise QCError("expected_character must name a reference")
        self.references = {}
        for name, path in sorted(references.items()):
            try:
                image = load_image(config_path.parent / path)
                features = {key: embedding(image, region) for key, region in self.regions.items()}
                if not all(feature.usable for feature in features.values()):
                    raise QCError("reference has an empty or unusable region")
                self.references[name] = features
            except QCError as error:
                raise QCError("reference image error: " + str(error)) from error

    def compare(self, frame, threshold=None):
        frame = Path(frame)
        threshold = self.threshold if threshold is None else threshold_value(threshold)
        image = load_image(frame)
        features = {key: embedding(image, region) for key, region in self.regions.items()}
        comparisons = []
        for name, reference in self.references.items():
            face_colour, face_pattern = similarities(features["face"], reference["face"])
            costume_colour, _ = similarities(features["costume"], reference["costume"])
            costume_pattern = texture_similarity(features["costume"], reference["costume"])
            face = 0.65 * face_colour + 0.35 * face_pattern
            costume = math.sqrt(costume_colour * costume_pattern)
            comparisons.append({"character": name, "face_similarity": round(face, 6), "costume_similarity": round(costume, 6),
                                "costume_colour_similarity": round(costume_colour, 6), "costume_pattern_similarity": round(costume_pattern, 6),
                                "character_score": round(0.7 * face + 0.3 * costume, 6)})
        comparisons.sort(key=lambda item: (-item["character_score"], item["character"]))
        best = comparisons[0]
        reasons = list(self.review_frames.get(frame.name, []))
        hard_review = bool(reasons)
        for key in ["face", "costume"]:
            if not features[key].usable:
                reasons.append(key + " region is blank or unusable")
                hard_review = True
            if best[key + "_similarity"] < threshold:
                reasons.append(key + " similarity below threshold")
        if len(comparisons) > 1 and best["character_score"] - comparisons[1]["character_score"] < 0.03:
            reasons.append("ambiguous best character")
            hard_review = True
        if self.expected_character is not None and best["character"] != self.expected_character:
            reasons.append("best character differs from expected character")
            hard_review = True
        return {"frame": frame.name, "best_character": best["character"], "face_similarity": best["face_similarity"],
                "costume_similarity": best["costume_similarity"], "score": min(best["face_similarity"], best["costume_similarity"]),
                "decision": "review" if reasons else "pass", "flagged": bool(reasons), "reason": "; ".join(reasons) if reasons else "both regions meet threshold",
                "threshold": threshold, "review_required": hard_review, "comparisons": comparisons}

def inspect_folder(matcher, frames, threshold=None):
    frames = Path(frames)
    if not frames.is_dir():
        raise QCError("frame folder is missing")
    paths = sorted(path for path in frames.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise QCError("frame folder contains no PNG/JPG images")
    rows = [matcher.compare(path, threshold) for path in paths]
    return sorted(rows, key=lambda row: (row["score"], row["frame"]))

def write_reports(rows, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (output / "report.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            safe = {key: row[key] for key in FIELDS}
            for key, value in safe.items():
                if isinstance(value, str) and value.startswith(("=", "+", "-", "@")):
                    safe[key] = "'" + value
            writer.writerow(safe)

def evaluate_threshold(rows, labels, threshold):
    threshold = threshold_value(threshold)
    if not isinstance(labels, list) or not labels:
        raise QCError("labels must be a nonempty list")
    if any(not isinstance(item, dict) or not isinstance(item.get("frame"), str) for item in labels):
        raise QCError("each label must contain a string frame filename")
    if len({item.get("frame") for item in labels if isinstance(item, dict)}) != len(labels):
        raise QCError("label filenames must be unique")
    indexed = {row["frame"]: row for row in rows}
    correct = false_pass = false_flag = positives = negatives = 0
    for item in labels:
        if not isinstance(item, dict) or item.get("label") not in {"match", "mismatch"} or item.get("frame") not in indexed:
            raise QCError("each label must name an inspected frame and be match or mismatch")
        row = indexed[item["frame"]]
        passed = row["score"] >= threshold and not row.get("review_required", False)
        match = item["label"] == "match"
        positives += match
        negatives += not match
        correct += passed == match
        false_pass += passed and not match
        false_flag += not passed and match
    return {"threshold": threshold, "accuracy": correct / len(labels), "correct": correct, "total": len(labels),
            "false_pass_count": false_pass, "false_flag_count": false_flag, "match_count": positives, "mismatch_count": negatives,
            "false_pass_rate": false_pass / negatives if negatives else None, "false_flag_rate": false_flag / positives if positives else None}

def calibrate(rows, labels, thresholds):
    if not thresholds:
        raise QCError("provide at least one threshold")
    results = [evaluate_threshold(rows, labels, value) for value in thresholds]
    best = max(results, key=lambda r: (r["accuracy"], -r["false_pass_count"], -r["false_flag_count"], -abs(r["threshold"] - DEFAULT_THRESHOLD)))
    return {"recommended_threshold": best["threshold"], "results": results,
            "selection_rule": "calibration accuracy; fewer false passes; fewer false flags; nearest default",
            "scope": "this labeled calibration set only; independently evaluate on held-out images"}

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for command in ["check", "calibrate"]:
        subparser = subcommands.add_parser(command)
        subparser.add_argument("--frames", type=Path, required=True)
        subparser.add_argument("--config", type=Path, required=True)
        subparser.add_argument("--output", type=Path, required=True)
        if command == "check":
            subparser.add_argument("--threshold", type=float)
        else:
            subparser.add_argument("--labels", type=Path, required=True)
            subparser.add_argument("--thresholds", type=float, nargs="+", default=[0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95])
    args = parser.parse_args(argv)
    try:
        if sys.version_info < (3, 11):
            raise QCError("Python 3.11 or newer is required")
        matcher = Matcher(args.config)
        rows = inspect_folder(matcher, args.frames, getattr(args, "threshold", None))
        if args.command == "calibrate":
            result = calibrate(rows, read_json(args.labels), args.thresholds)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"frames": len(rows), "recommended_threshold": result["recommended_threshold"]}))
        else:
            write_reports(rows, args.output)
            print(json.dumps({"frames": len(rows), "flagged": sum(row["flagged"] for row in rows), "output": str(args.output)}))
        return 0
    except QCError as error:
        print("QC error: " + str(error), file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
````

## File: generate_samples.py
````python
"""Generate original geometric cartoon fixtures locally; no external art/models.

The calibration and evaluation seeds and cases are fixed before measurement.
They exercise a small aligned, frontal rendering family, not real-world accuracy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from PIL import Image, ImageDraw, ImageEnhance

CHARACTERS = {
    "Mira": {"face": (237, 193, 153), "hair": (39, 49, 74), "costume": (41, 113, 211), "stripe": (9, 45, 96)},
    "Sol": {"face": (131, 187, 216), "hair": (73, 42, 25), "costume": (222, 135, 45), "stripe": (247, 240, 222)},
    "Vex": {"face": (120, 205, 118), "hair": (71, 27, 93), "costume": (41, 113, 211), "stripe": (9, 45, 96)},
}
POSES = ["neutral", "wave", "lean_left", "lean_right"]
SPLITS = {"calibration": 31871, "evaluation": 92083, "verification": 76129}

def portrait(character, pose="neutral", dx=0, dy=0, brightness=1.0, wrong_costume=False):
    style = CHARACTERS[character]
    image = Image.new("RGB", (128, 160), (247, 249, 251))
    draw = ImageDraw.Draw(image)
    lean = -4 if pose == "lean_left" else 4 if pose == "lean_right" else 0
    head_x = dx + (lean // 2)
    draw.line((45 + lean, 84, 24, 108), fill=style["face"], width=12)
    endpoint = (103, 40) if pose == "wave" else (104, 108)
    draw.line((83 + lean, 84, *endpoint), fill=style["face"], width=12)
    body = [(43, 71), (85, 71), (91 + lean, 129), (37 + lean, 129)]
    costume = ((215, 51, 158) if character != "Sol" else (55, 155, 62)) if wrong_costume else style["costume"]
    draw.polygon(body, fill=costume)
    if character == "Sol":
        for x in [51, 64, 77]:
            draw.line((x, 77, x + lean, 126), fill=style["stripe"], width=4)
    else:
        for y in [80, 94, 108, 122]:
            draw.line((43 + lean // 2, y, 85 + lean // 2, y), fill=style["stripe"], width=4)
    draw.line((49 + lean, 132, 45 + lean, 149), fill=(35, 41, 54), width=12)
    draw.line((78 + lean, 132, 83 + lean, 149), fill=(35, 41, 54), width=12)
    draw.ellipse((33 + head_x, 12 + dy, 95 + head_x, 64 + dy), fill=style["hair"])
    draw.ellipse((36 + head_x, 25 + dy, 92 + head_x, 65 + dy), fill=style["face"])
    if character == "Mira":
        for x in [52, 75]:
            draw.ellipse((x + head_x - 3, 41 + dy, x + head_x + 3, 47 + dy), fill=(20, 24, 31))
        draw.arc((55 + head_x, 47 + dy, 76 + head_x, 58 + dy), 0, 180, fill=(84, 35, 41), width=3)
    elif character == "Sol":
        for x in [51, 76]:
            draw.rectangle((x + head_x - 4, 40 + dy, x + head_x + 4, 44 + dy), fill=(20, 24, 31))
        draw.line((55 + head_x, 54 + dy, 76 + head_x, 54 + dy), fill=(52, 40, 64), width=3)
    else:
        draw.line((46 + head_x, 40 + dy, 57 + head_x, 46 + dy), fill=(16, 26, 20), width=4)
        draw.line((73 + head_x, 46 + dy, 84 + head_x, 40 + dy), fill=(16, 26, 20), width=4)
        draw.polygon([(63 + head_x, 44 + dy), (58 + head_x, 53 + dy), (69 + head_x, 53 + dy)], fill=(52, 75, 39))
        draw.line((54 + head_x, 59 + dy, 77 + head_x, 59 + dy), fill=(20, 46, 29), width=4)
    return ImageEnhance.Brightness(image).enhance(brightness)

def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")

def generate(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    references = destination / "references"
    references.mkdir(exist_ok=True)
    for character in ["Mira", "Sol"]:
        portrait(character).save(references / (character + ".png"))
    write_json(destination / "config.json", {"references": {"Mira": "references/Mira.png", "Sol": "references/Sol.png"}, "threshold": 0.80})
    for split, seed in SPLITS.items():
        rng = random.Random(seed)
        frames = destination / split / "frames"
        frames.mkdir(parents=True, exist_ok=True)
        labels = []
        for index in range(32):
            character = "Mira" if index < 8 or 14 <= index < 20 else "Sol" if index < 24 else "Vex"
            label = "match" if index < 14 else "mismatch"
            wrong_costume = 14 <= index < 24
            suffix = ".jpg" if index % 4 == 0 else ".png"
            filename = "frame_" + str(index + 1).zfill(2) + suffix
            image = portrait(character, POSES[index % 4], rng.randint(-2, 2), rng.randint(-1, 1), rng.uniform(0.96, 1.04), wrong_costume)
            image.save(frames / filename, quality=90)
            labels.append({"frame": filename, "label": label, "case": "same_character_different_pose" if label == "match" else "wrong_costume_colour" if wrong_costume else "unregistered_character", "character": character, "pose": POSES[index % 4]})
        write_json(destination / split / "labels.json", labels)
    demo = destination / "demo"
    demo.mkdir(exist_ok=True)
    for name, image in {
        "same_character_pose.png": portrait("Mira", "wave", 1, 0, 1.02),
        "wrong_costume.png": portrait("Mira", "wave", 1, 0, 1.02, True),
        "different_character.png": portrait("Vex", "neutral"),
        "known_second_character.jpg": portrait("Sol", "lean_left"),
    }.items():
        image.save(demo / name, quality=90)
    unsupported = destination / "unsupported"
    unsupported.mkdir(exist_ok=True)
    Image.new("RGB", (128, 160), (247, 249, 251)).save(unsupported / "blank.png")
    portrait("Mira", brightness=0.40).save(unsupported / "severe_lighting.png")
    occluded = portrait("Mira")
    ImageDraw.Draw(occluded).rectangle((32, 8, 96, 66), fill=(247, 249, 251))
    occluded.save(unsupported / "occluded.png")
    # Metadata marks a view the simple descriptor cannot certify automatically.
    portrait("Mira").save(unsupported / "marked_profile.png")
    write_json(destination / "unsupported-config.json", {"references": {"Mira": "references/Mira.png", "Sol": "references/Sol.png"},
        "review_frames": {"marked_profile.png": ["operator-marked unsupported profile/back view"], "severe_lighting.png": ["severe lighting change"]}})
    files = [{"path": str(path.relative_to(destination)).replace("\\", "/"), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in sorted(destination.rglob("*")) if path.is_file() and path.name != "manifest.json"]
    write_json(destination / "manifest.json", {"generator": "generate_samples.py", "seeds": SPLITS, "split_sizes": {name: 32 for name in SPLITS},
        "provenance": "Original geometric shapes rendered by this source; no external images, fonts, copyrighted character art or model weights",
        "scope": "controlled aligned frontal cartoon family; body poses and modest position/lighting variation; no claim of real-world generalisation", "files": files})
    return destination

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "examples")
    args = parser.parse_args()
    generated = generate(args.output)
    print(json.dumps({"generated": str(generated), "split_sizes": {name: 32 for name in SPLITS}, "seeds": SPLITS}))
````

## File: run_offline_tests.py
````python
"""Run the real test suite while rejecting DNS and outbound sockets."""
from __future__ import annotations
import datetime as dt
import json
from pathlib import Path
import socket
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

def main():
    blockers = [patch.object(socket, name, side_effect=AssertionError("network prohibited during offline verification")) for name in ["getaddrinfo", "create_connection"]]
    blockers += [patch.object(socket.socket, name, side_effect=AssertionError("outbound socket prohibited during offline verification")) for name in ["connect", "connect_ex", "sendto"]]
    mocks = [blocker.start() for blocker in blockers]
    try:
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_*.py")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        calls = sum(mock.call_count for mock in mocks)
        summary = {"observed_at": dt.datetime.now(dt.timezone.utc).isoformat(), "tests": result.testsRun,
                   "failures": len(result.failures), "errors": len(result.errors), "skipped": len(result.skipped),
                   "blocked_network_calls": calls, "result": "PASS" if result.wasSuccessful() and calls == 0 else "FAIL",
                   "scope": "actual local test run with DNS/outbound socket operations blocked; dependency already installed"}
        (ROOT / "test-results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary))
        return 0 if summary["result"] == "PASS" else 1
    finally:
        for blocker in reversed(blockers):
            blocker.stop()

if __name__ == "__main__":
    raise SystemExit(main())
````

## File: unpack_submission.py
````python
"""Extract this single Markdown package without escaping the chosen output folder."""
from __future__ import annotations
import argparse
from pathlib import Path
import re

def extract(source, output):
    text = Path(source).read_bytes().decode("utf-8")
    lines = text.splitlines(keepends=True)
    files = {}
    index = 0
    while index < len(lines):
        if not lines[index].startswith("## File: "):
            index += 1
            continue
        name = lines[index][len("## File: "):].strip()
        relative = Path(name)
        if relative.is_absolute() or ":" in name or "\\" in name or any(part == ".." or part.startswith(".") for part in relative.parts):
            raise ValueError("unsafe package filename")
        if not name or name.casefold() in {path.casefold() for path in files}:
            raise ValueError("empty or duplicate package filename")
        index += 1
        if index >= len(lines) or not re.fullmatch(chr(96) + r"{4,}[a-z]*\r?\n", lines[index]):
            raise ValueError("missing fenced file content")
        fence = lines[index].rstrip("\r\n").rstrip("abcdefghijklmnopqrstuvwxyz")
        index += 1
        content = []
        while index < len(lines) and lines[index].rstrip("\r\n") != fence:
            content.append(lines[index])
            index += 1
        if index >= len(lines):
            raise ValueError("unterminated fenced file content")
        files[name] = "".join(content).encode("utf-8")
        index += 1
    if not files:
        raise ValueError("no package files")
    output = Path(output).resolve()
    targets = {}
    for name, content in files.items():
        target = (output / name).resolve()
        if not target.is_relative_to(output):
            raise ValueError("package path escapes output directory")
        if target.exists() and target.read_bytes() != content:
            raise FileExistsError("refusing to overwrite a different existing file")
        targets[target] = content
    for target, content in targets.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return len(files)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print("Extracted", extract(args.source, args.output), "text files. Run generate_samples.py before the offline tests.")
````

## File: tests/test_character_qc.py
````python
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from character_qc import FIELDS, Matcher, QCError, calibrate, evaluate_threshold, inspect_folder, main, read_json, threshold_value, validate_region, write_reports


class CharacterQCTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = BASE / "examples"
        cls.matcher = Matcher(cls.examples / "config.json")
        cls.calibration_labels = read_json(cls.examples / "calibration/labels.json")
        cls.calibration_rows = inspect_folder(cls.matcher, cls.examples / "calibration/frames")
        cls.calibration = calibrate(cls.calibration_rows, cls.calibration_labels, [.60, .65, .70, .75, .80, .85, .90, .95])
        cls.threshold = cls.calibration["recommended_threshold"]
        cls.labels = read_json(cls.examples / "evaluation/labels.json")
        cls.rows = inspect_folder(cls.matcher, cls.examples / "evaluation/frames", cls.threshold)
        cls.by_name = {row["frame"]: row for row in cls.rows}

    def setUp(self):
        parent = BASE / ".test-work"
        parent.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="qc-", dir=parent)
        self.addCleanup(self.temporary.cleanup)
        self.work = Path(self.temporary.name).resolve()
        self.assertTrue(self.work.is_relative_to(BASE))

    def config(self, **updates):
        value = {"references": {name: str(self.examples / "references" / (name + ".png")) for name in ["Mira", "Sol"]}}
        value.update(updates)
        path = self.work / "config.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def test_all_registered_characters_match(self):
        for label in self.labels:
            if label["label"] == "match":
                with self.subTest(frame=label["frame"]):
                    row = self.by_name[label["frame"]]
                    self.assertEqual(row["best_character"], label["character"])
                    self.assertFalse(row["flagged"])

    def test_wrong_costume_colour_is_flagged(self):
        for label in self.labels:
            if label["case"] == "wrong_costume_colour":
                with self.subTest(frame=label["frame"]):
                    row = self.by_name[label["frame"]]
                    self.assertEqual(row["best_character"], label["character"])
                    self.assertTrue(row["flagged"])
                    self.assertIn("costume similarity below threshold", row["reason"])

    def test_unregistered_character_is_flagged(self):
        for label in self.labels:
            if label["case"] == "unregistered_character":
                with self.subTest(frame=label["frame"]):
                    row = self.by_name[label["frame"]]
                    self.assertTrue(row["flagged"])
                    self.assertIn("face similarity below threshold", row["reason"])

    def test_png_jpg_demo_and_pose(self):
        expected = {"same_character_pose.png": ("Mira", False), "wrong_costume.png": ("Mira", True),
                    "different_character.png": (None, True), "known_second_character.jpg": ("Sol", False)}
        for filename, (character, flagged) in expected.items():
            with self.subTest(frame=filename):
                row = self.matcher.compare(self.examples / "demo" / filename, self.threshold)
                if character:
                    self.assertEqual(row["best_character"], character)
                self.assertEqual(row["flagged"], flagged)

    def test_every_frame_has_both_scores_for_every_reference(self):
        for row in self.rows:
            self.assertEqual({r["character"] for r in row["comparisons"]}, {"Mira", "Sol"})
            for comparison in row["comparisons"]:
                for key in ["face_similarity", "costume_similarity", "costume_colour_similarity", "costume_pattern_similarity"]:
                    self.assertGreaterEqual(comparison[key], 0)
                    self.assertLessEqual(comparison[key], 1)

    def test_actual_score_threshold_boundary(self):
        frame = self.examples / "demo/same_character_pose.png"
        row = self.matcher.compare(frame, 0)
        self.assertFalse(self.matcher.compare(frame, row["score"])["flagged"])
        self.assertTrue(self.matcher.compare(frame, row["score"] + .000001)["flagged"])

    def test_accuracy_and_rate_denominators(self):
        rows = [{"frame": "a", "score": .9}, {"frame": "b", "score": .6}, {"frame": "c", "score": .7}]
        labels = [{"frame": "a", "label": "match"}, {"frame": "b", "label": "match"}, {"frame": "c", "label": "mismatch"}]
        result = evaluate_threshold(rows, labels, .65)
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["false_pass_rate"], 1)
        self.assertEqual(result["false_flag_rate"], .5)
        one_class = evaluate_threshold(rows, labels[:2], .65)
        self.assertIsNone(one_class["false_pass_rate"])

    def test_calibration_then_evaluation_target(self):
        result = evaluate_threshold(self.rows, self.labels, self.threshold)
        self.assertGreaterEqual(result["accuracy"], .9)
        self.assertEqual(self.calibration["recommended_threshold"], .8)
        self.assertEqual(len(self.calibration["results"]), 8)

    def test_empty_missing_corrupt_and_blank_reference_errors(self):
        empty = self.work / "empty.png"
        empty.write_bytes(b"")
        blank = self.work / "blank.png"
        Image.new("RGB", (128, 160), "white").save(blank)
        for references in [{}, {"Mira": str(self.work / "missing.png")}, {"Mira": str(empty)}, {"Mira": str(blank)}]:
            with self.subTest(references=references):
                with self.assertRaisesRegex(QCError, "reference"):
                    Matcher(self.config(references=references))

    def test_empty_missing_frame_folder_errors(self):
        empty = self.work / "empty"
        empty.mkdir()
        for path in [empty, self.work / "missing"]:
            with self.assertRaisesRegex(QCError, "frame folder"):
                inspect_folder(self.matcher, path)

    def test_invalid_thresholds_and_regions(self):
        for value in [True, None, float("nan"), float("inf"), -.1, 1.1]:
            with self.subTest(value=value), self.assertRaises(QCError):
                threshold_value(value)
        for region in [[.2, .2, .1, .9], [-.1, 0, 1, 1], [0, 0, 1], [0, 0, True, 1]]:
            with self.subTest(region=region), self.assertRaises(QCError):
                validate_region(region)

    def test_invalid_labels_are_readable_errors(self):
        for labels in [[], [{"frame": "no.png", "label": "match"}], [{"frame": "a", "label": "maybe"}],
                       [{"frame": [], "label": "match"}], [{"frame": "a", "label": "match"}] * 2]:
            with self.subTest(labels=labels), self.assertRaises(QCError):
                evaluate_threshold(self.rows, labels, .8)

    def test_reports_are_worst_first_and_valid_csv_json(self):
        write_reports(self.rows, self.work)
        saved = read_json(self.work / "report.json")
        self.assertEqual(saved, self.rows)
        self.assertEqual([r["score"] for r in saved], sorted(r["score"] for r in saved))
        with (self.work / "report.csv").open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames, FIELDS)
            self.assertEqual(len(list(reader)), len(self.labels))

    def test_csv_formula_prefix_neutralised(self):
        row = dict(self.rows[0], frame="=frame.png")
        write_reports([row], self.work)
        with (self.work / "report.csv").open(encoding="utf-8", newline="") as stream:
            saved = next(csv.DictReader(stream))
        self.assertEqual(saved["frame"], "'=frame.png")
        self.assertEqual(read_json(self.work / "report.json")[0]["frame"], "=frame.png")

    def test_blank_and_explicit_unsupported_views_require_review(self):
        matcher = Matcher(self.examples / "unsupported-config.json")
        for row in inspect_folder(matcher, self.examples / "unsupported"):
            with self.subTest(frame=row["frame"]):
                self.assertTrue(row["flagged"])
                self.assertEqual(row["decision"], "review")
        blank = matcher.compare(self.examples / "unsupported/blank.png", 0)
        self.assertTrue(blank["review_required"])
        self.assertTrue(blank["flagged"])

    def test_review_annotations_survive_zero_threshold_calibration(self):
        matcher = Matcher(self.config(review_frames={"same_character_pose.png": ["profile view not supported"]}))
        row = matcher.compare(self.examples / "demo/same_character_pose.png", 0)
        result = evaluate_threshold([row], [{"frame": row["frame"], "label": "mismatch"}], 0)
        self.assertEqual(result["false_pass_count"], 0)

    def test_expected_character_can_flag_known_wrong_character(self):
        matcher = Matcher(self.config(expected_character="Mira"))
        row = matcher.compare(self.examples / "demo/known_second_character.jpg", self.threshold)
        self.assertEqual(row["best_character"], "Sol")
        self.assertIn("differs from expected character", row["reason"])
        self.assertTrue(row["flagged"])

    def test_cli_check_and_calibrate_write_outputs(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["check", "--frames", str(self.examples / "demo"), "--config", str(self.examples / "config.json"), "--output", str(self.work / "reports")]), 0)
            self.assertEqual(main(["calibrate", "--frames", str(self.examples / "calibration/frames"), "--config", str(self.examples / "config.json"), "--labels", str(self.examples / "calibration/labels.json"), "--output", str(self.work / "calibration.json")]), 0)
        self.assertEqual(len(read_json(self.work / "reports/report.json")), 4)
        self.assertEqual(read_json(self.work / "calibration.json")["recommended_threshold"], self.threshold)

    def test_cli_error_has_clear_message_and_exit_two(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            result = main(["check", "--frames", str(self.examples / "demo"), "--config", str(self.config(references={})), "--output", str(self.work / "reports")])
        self.assertEqual(result, 2)
        self.assertIn("QC error: empty or missing reference map", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())

    def test_input_manifest_and_original_split_hashes(self):
        manifest = read_json(self.examples / "manifest.json")
        for record in manifest["files"]:
            self.assertEqual(hashlib.sha256((self.examples / record["path"]).read_bytes()).hexdigest(), record["sha256"])
        hashes = [{hashlib.sha256(path.read_bytes()).hexdigest() for path in (self.examples / split / "frames").iterdir()} for split in ["calibration", "evaluation"]]
        self.assertFalse(hashes[0] & hashes[1])
        self.assertEqual([len(items) for items in hashes], [32, 32])

    def test_costume_pattern_changes_are_measured(self):
        path = self.work / "plain.png"
        image = Image.open(self.examples / "references/Mira.png").convert("RGB")
        draw = ImageDraw.Draw(image)
        for y in [80, 94, 108, 122]:
            draw.line((43, y, 85, y), fill=(41, 113, 211), width=4)
        image.save(path)
        changed = self.matcher.compare(path)["comparisons"]
        correct = next(row for row in changed if row["character"] == "Mira")
        self.assertLess(correct["costume_pattern_similarity"], .9)
        self.assertGreater(correct["face_similarity"], .99)


if __name__ == "__main__":
    unittest.main()
````

## File: README.md
````text
# Character appearance QC for animated frames

This is a small offline learning tool for aligned, single-character, frontal cartoon frames. It reads a PNG/JPG folder and a JSON reference map, compares face and costume regions against every character reference, identifies the best candidate and sends low-confidence frames to review. It uses no network service, credentials, pretrained model or GPU.

## Run

Python 3.11 or newer is required. The one external dependency is Pillow 13.0.0, used to decode PNG/JPEG, handle EXIF orientation, crop/resize regions and draw the original fixtures. Its official project is https://python-pillow.github.io/ and its source is https://github.com/python-pillow/Pillow. Install the pinned dependency once; all following generation, inspection, calibration and tests run offline. No model weights are included or downloaded. The standard-library modules need no separate installation.

    python -m pip install -r requirements.txt
    python generate_samples.py
    python character_qc.py calibrate --frames examples/calibration/frames --config examples/config.json --labels examples/calibration/labels.json --output sample-output/calibration.json
    python character_qc.py check --frames examples/demo --config examples/config.json --threshold 0.80 --output sample-output/demo
    python run_offline_tests.py

A compact configuration is {"Mira": "references/Mira.png", "Sol": "references/Sol.png"}; paths resolve relative to the config file. The expanded form in examples/config.json uses a references object and optionally threshold, regions, review_frames and expected_character. Region coordinates are normalised left/top/right/bottom values. The default face region is [0.22,0.05,0.78,0.43] and costume region is [0.22,0.43,0.78,0.90]. Supply suitable boxes for your own framing; there is no automatic face/person locator.

## What the scores mean

Inside each supplied region, the tool removes an approximately uniform corner background, measures foreground RGB means and colour histograms, and normalises the foreground bounds. The face appearance score combines colour agreement with a small grayscale DCT perceptual hash. It describes appearance similarity of that region, not a learned face identity or biometric probability.

The costume score combines colour agreement with foreground-internal gradient orientation and edge-density agreement. Using texture statistics reduces the sensitivity of a whole-region perceptual hash to body lean. It still loses spatial detail: different costumes with similar colours and texture statistics can pass. Scores range from 0 to 1 and are reported to six decimals; they are heuristic similarities, not confidence probabilities.

The best character uses 70% face and 30% costume appearance agreement. A frame is flagged if either region score is below the threshold, the best character is ambiguous, a region is blank/unusable, an expected character differs, or review_frames explicitly marks the view as unsupported. JSON includes both scores for every reference plus costume colour/pattern components. CSV includes the best character, both scores, minimum score, decision and reason. Reports are sorted worst-first by the minimum score. Formula-like CSV text is prefixed with an apostrophe; JSON retains the original filename.

## Calibration and evidence

Labels are a list of objects such as {"frame":"frame_01.png","label":"match"}. The calibration command evaluates eight default thresholds and reports accuracy, false-pass count/rate and false-flag count/rate. False-pass rate divides mismatches incorrectly passed by all mismatches; false-flag rate divides matches incorrectly flagged by all matches. A missing class has an undefined rate, represented as null. Threshold selection uses calibration accuracy, then fewer false passes, fewer false flags and proximity to the default. Equality with the threshold passes unless another review condition applies.

The original calibration and evaluation renderings each have 32 frames with different fixed seeds: 14 matches in different body poses, 10 same-face wrong-costume-colour mismatches and 8 unregistered-character mismatches. PNG and JPEG are included. All art is original geometric drawing; there are no redistributed character designs, external photographs or model weights. These are deliberately controlled aligned cartoon cases, not an animation industry benchmark.

The initial whole-region costume pHash implementation had 29/32 calibration accuracy and 28/32 evaluation accuracy, with four false flags and no false passes on evaluation. That failure is retained in development/initial-metrics.json with the initial source and original input manifest. The costume texture correction preserved every original image and label; the calibration-selected threshold became 0.80. The corrected original evaluation is 32/32, with zero false passes/flags. Because that evaluation was inspected during debugging, it is development evaluation rather than a pristine unseen benchmark. An additional verification seed was frozen before the correction; independent reviewer testing is separate and must be reported as such. No real-world accuracy or selection probability is claimed.

## Limits and review

Stylised or 3D faces, profile/back views, multiple characters, occlusion, substantial lighting changes, backgrounds, zoom and moving crops can defeat these descriptors. Similar-looking faces can pass incorrectly. Body or camera rotation can change pattern orientation. A single reference does not represent every valid costume or pose. The program does not reliably discover those conditions automatically: mark known unsupported frames in review_frames and have a reviewer decide. Blank/unusable regions are detected automatically. A back view must not be certified solely because the costume matches. Real footage needs aligned regions, representative labeled calibration/evaluation samples, additional references or a more capable licensed model, and human review of suspicious or unsupported cases.

Correctly matching any registered character is normally allowed. If a sequence must contain one particular character, use expected_character; otherwise a frame of Sol can legitimately match the Sol reference rather than being called a Mira mismatch. An unregistered character should be flagged when neither reference's appearance matches, but this prototype cannot guarantee open-set recognition.

All project code and original fixture art are provided under MIT. Pillow remains a separately installed dependency under its own license, recorded in dependency-provenance.json. The package has not been accepted by a client, and its results do not prove payment or improved reputation.
````

## File: requirements.txt
````text
Pillow==13.0.0
````

## File: LICENSE
````text
MIT License

Copyright (c) 2026 AI Income project contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
````

## File: dependency-provenance.json
````json
{
  "dependency": "Pillow",
  "version": "13.0.0",
  "requires_python": ">=3.11",
  "license_expression": "MIT-CMU",
  "license_field": null,
  "installed_license_files": [
    {
      "filename": "LICENSE",
      "sha256": "09d035982932aa7d5055ac176b5f5db021a15e95fd4144c9374fc1cbea50c992"
    }
  ],
  "observed_python": "3.12.16",
  "source": "already installed Codex desktop runtime distribution metadata; not a new download",
  "official_project": "https://python-pillow.github.io/",
  "official_source": "https://github.com/python-pillow/Pillow",
  "third_party_code_or_model_weights_bundled": false
}
````

## File: test-results.json
````json
{
  "observed_at": "2026-12-16T07:59:28.438266+00:00",
  "tests": 21,
  "failures": 0,
  "errors": 0,
  "skipped": 0,
  "blocked_network_calls": 0,
  "result": "PASS",
  "scope": "actual local test run with DNS/outbound socket operations blocked; dependency already installed"
}
````

## File: examples/config.json
````json
{
  "references": {
    "Mira": "references/Mira.png",
    "Sol": "references/Sol.png"
  },
  "threshold": 0.8
}
````

## File: examples/unsupported-config.json
````json
{
  "references": {
    "Mira": "references/Mira.png",
    "Sol": "references/Sol.png"
  },
  "review_frames": {
    "marked_profile.png": [
      "operator-marked unsupported profile/back view"
    ],
    "severe_lighting.png": [
      "severe lighting change"
    ]
  }
}
````

## File: examples/calibration/labels.json
````json
[
  {
    "frame": "frame_01.jpg",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "neutral"
  },
  {
    "frame": "frame_02.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "wave"
  },
  {
    "frame": "frame_03.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "lean_left"
  },
  {
    "frame": "frame_04.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "lean_right"
  },
  {
    "frame": "frame_05.jpg",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "neutral"
  },
  {
    "frame": "frame_06.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "wave"
  },
  {
    "frame": "frame_07.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "lean_left"
  },
  {
    "frame": "frame_08.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "lean_right"
  },
  {
    "frame": "frame_09.jpg",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Sol",
    "pose": "neutral"
  },
  {
    "frame": "frame_10.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Sol",
    "pose": "wave"
  },
  {
    "frame": "frame_11.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Sol",
    "pose": "lean_left"
  },
  {
    "frame": "frame_12.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Sol",
    "pose": "lean_right"
  },
  {
    "frame": "frame_13.jpg",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Sol",
    "pose": "neutral"
  },
  {
    "frame": "frame_14.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Sol",
    "pose": "wave"
  },
  {
    "frame": "frame_15.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Mira",
    "pose": "lean_left"
  },
  {
    "frame": "frame_16.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Mira",
    "pose": "lean_right"
  },
  {
    "frame": "frame_17.jpg",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Mira",
    "pose": "neutral"
  },
  {
    "frame": "frame_18.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Mira",
    "pose": "wave"
  },
  {
    "frame": "frame_19.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Mira",
    "pose": "lean_left"
  },
  {
    "frame": "frame_20.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Mira",
    "pose": "lean_right"
  },
  {
    "frame": "frame_21.jpg",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Sol",
    "pose": "neutral"
  },
  {
    "frame": "frame_22.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Sol",
    "pose": "wave"
  },
  {
    "frame": "frame_23.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Sol",
    "pose": "lean_left"
  },
  {
    "frame": "frame_24.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Sol",
    "pose": "lean_right"
  },
  {
    "frame": "frame_25.jpg",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "neutral"
  },
  {
    "frame": "frame_26.png",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "wave"
  },
  {
    "frame": "frame_27.png",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "lean_left"
  },
  {
    "frame": "frame_28.png",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "lean_right"
  },
  {
    "frame": "frame_29.jpg",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "neutral"
  },
  {
    "frame": "frame_30.png",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "wave"
  },
  {
    "frame": "frame_31.png",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "lean_left"
  },
  {
    "frame": "frame_32.png",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "lean_right"
  }
]
````

## File: examples/evaluation/labels.json
````json
[
  {
    "frame": "frame_01.jpg",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "neutral"
  },
  {
    "frame": "frame_02.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "wave"
  },
  {
    "frame": "frame_03.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "lean_left"
  },
  {
    "frame": "frame_04.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "lean_right"
  },
  {
    "frame": "frame_05.jpg",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "neutral"
  },
  {
    "frame": "frame_06.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "wave"
  },
  {
    "frame": "frame_07.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "lean_left"
  },
  {
    "frame": "frame_08.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "lean_right"
  },
  {
    "frame": "frame_09.jpg",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Sol",
    "pose": "neutral"
  },
  {
    "frame": "frame_10.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Sol",
    "pose": "wave"
  },
  {
    "frame": "frame_11.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Sol",
    "pose": "lean_left"
  },
  {
    "frame": "frame_12.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Sol",
    "pose": "lean_right"
  },
  {
    "frame": "frame_13.jpg",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Sol",
    "pose": "neutral"
  },
  {
    "frame": "frame_14.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Sol",
    "pose": "wave"
  },
  {
    "frame": "frame_15.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Mira",
    "pose": "lean_left"
  },
  {
    "frame": "frame_16.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Mira",
    "pose": "lean_right"
  },
  {
    "frame": "frame_17.jpg",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Mira",
    "pose": "neutral"
  },
  {
    "frame": "frame_18.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Mira",
    "pose": "wave"
  },
  {
    "frame": "frame_19.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Mira",
    "pose": "lean_left"
  },
  {
    "frame": "frame_20.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Mira",
    "pose": "lean_right"
  },
  {
    "frame": "frame_21.jpg",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Sol",
    "pose": "neutral"
  },
  {
    "frame": "frame_22.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Sol",
    "pose": "wave"
  },
  {
    "frame": "frame_23.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Sol",
    "pose": "lean_left"
  },
  {
    "frame": "frame_24.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Sol",
    "pose": "lean_right"
  },
  {
    "frame": "frame_25.jpg",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "neutral"
  },
  {
    "frame": "frame_26.png",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "wave"
  },
  {
    "frame": "frame_27.png",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "lean_left"
  },
  {
    "frame": "frame_28.png",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "lean_right"
  },
  {
    "frame": "frame_29.jpg",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "neutral"
  },
  {
    "frame": "frame_30.png",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "wave"
  },
  {
    "frame": "frame_31.png",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "lean_left"
  },
  {
    "frame": "frame_32.png",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "lean_right"
  }
]
````

## File: examples/verification/labels.json
````json
[
  {
    "frame": "frame_01.jpg",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "neutral"
  },
  {
    "frame": "frame_02.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "wave"
  },
  {
    "frame": "frame_03.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "lean_left"
  },
  {
    "frame": "frame_04.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "lean_right"
  },
  {
    "frame": "frame_05.jpg",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "neutral"
  },
  {
    "frame": "frame_06.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "wave"
  },
  {
    "frame": "frame_07.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "lean_left"
  },
  {
    "frame": "frame_08.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Mira",
    "pose": "lean_right"
  },
  {
    "frame": "frame_09.jpg",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Sol",
    "pose": "neutral"
  },
  {
    "frame": "frame_10.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Sol",
    "pose": "wave"
  },
  {
    "frame": "frame_11.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Sol",
    "pose": "lean_left"
  },
  {
    "frame": "frame_12.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Sol",
    "pose": "lean_right"
  },
  {
    "frame": "frame_13.jpg",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Sol",
    "pose": "neutral"
  },
  {
    "frame": "frame_14.png",
    "label": "match",
    "case": "same_character_different_pose",
    "character": "Sol",
    "pose": "wave"
  },
  {
    "frame": "frame_15.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Mira",
    "pose": "lean_left"
  },
  {
    "frame": "frame_16.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Mira",
    "pose": "lean_right"
  },
  {
    "frame": "frame_17.jpg",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Mira",
    "pose": "neutral"
  },
  {
    "frame": "frame_18.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Mira",
    "pose": "wave"
  },
  {
    "frame": "frame_19.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Mira",
    "pose": "lean_left"
  },
  {
    "frame": "frame_20.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Mira",
    "pose": "lean_right"
  },
  {
    "frame": "frame_21.jpg",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Sol",
    "pose": "neutral"
  },
  {
    "frame": "frame_22.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Sol",
    "pose": "wave"
  },
  {
    "frame": "frame_23.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Sol",
    "pose": "lean_left"
  },
  {
    "frame": "frame_24.png",
    "label": "mismatch",
    "case": "wrong_costume_colour",
    "character": "Sol",
    "pose": "lean_right"
  },
  {
    "frame": "frame_25.jpg",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "neutral"
  },
  {
    "frame": "frame_26.png",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "wave"
  },
  {
    "frame": "frame_27.png",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "lean_left"
  },
  {
    "frame": "frame_28.png",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "lean_right"
  },
  {
    "frame": "frame_29.jpg",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "neutral"
  },
  {
    "frame": "frame_30.png",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "wave"
  },
  {
    "frame": "frame_31.png",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "lean_left"
  },
  {
    "frame": "frame_32.png",
    "label": "mismatch",
    "case": "unregistered_character",
    "character": "Vex",
    "pose": "lean_right"
  }
]
````

## File: examples/manifest.json
````json
{
  "generator": "generate_samples.py",
  "seeds": {
    "calibration": 31871,
    "evaluation": 92083,
    "verification": 76129
  },
  "split_sizes": {
    "calibration": 32,
    "evaluation": 32,
    "verification": 32
  },
  "provenance": "Original geometric shapes rendered by this source; no external images, fonts, copyrighted character art or model weights",
  "scope": "controlled aligned frontal cartoon family; body poses and modest position/lighting variation; no claim of real-world generalisation",
  "files": [
    {
      "path": "calibration/frames/frame_01.jpg",
      "sha256": "3973716052f7f50877aa5eb913e488a4e5b0bdce561f21ac6371290c81ebf905"
    },
    {
      "path": "calibration/frames/frame_02.png",
      "sha256": "71eca0645c38e33cb87ff3a578880c8a1018f15376f5e6b7e101a7432ca3a773"
    },
    {
      "path": "calibration/frames/frame_03.png",
      "sha256": "a114e8d5f85a8a837216d12f302e9661114a3a4530053771d85fee4d9ae5c3bc"
    },
    {
      "path": "calibration/frames/frame_04.png",
      "sha256": "a55d34e8ad8318ca58fc57c01bef246078b58469a03b7befeee76cc49443ec67"
    },
    {
      "path": "calibration/frames/frame_05.jpg",
      "sha256": "3e80c5e00909d18f31d12a68df4aaa737846820de2753c92124898bb0345dc47"
    },
    {
      "path": "calibration/frames/frame_06.png",
      "sha256": "fc336a1cb6b7d4361be7af1ed59e96f89cbd4682e17d098c7e222ef077160bd1"
    },
    {
      "path": "calibration/frames/frame_07.png",
      "sha256": "3bb60b5a8bfc63adcf712b300d9abbcf99bd6ff57fde31b56aab5b9a362d9c60"
    },
    {
      "path": "calibration/frames/frame_08.png",
      "sha256": "1aff74edde6fc12e5dd2ee0f62a8da68f518a922548b41bb4b19ea2804f4508c"
    },
    {
      "path": "calibration/frames/frame_09.jpg",
      "sha256": "bd8fba25d983594c0ef84ddc0e6bb6ea15fac132d2db92bd4f7cff840f3fe932"
    },
    {
      "path": "calibration/frames/frame_10.png",
      "sha256": "d09926ab112d1ef950e5e21a9fd97fb7b98da4cc71f0880d0814767d1da6fc07"
    },
    {
      "path": "calibration/frames/frame_11.png",
      "sha256": "78abb3381c7b7863410ce4a1497c1d17fe589b337b700a4317ed47041eba35b2"
    },
    {
      "path": "calibration/frames/frame_12.png",
      "sha256": "ebe7b234aaa55c5d7e43aa1e7a623f273463e02f30dd2341a38adb3bebd7ef38"
    },
    {
      "path": "calibration/frames/frame_13.jpg",
      "sha256": "5164de25fe13f1a0a683ffde3113175e70942d5ecae4502f4d150b7303069003"
    },
    {
      "path": "calibration/frames/frame_14.png",
      "sha256": "90d8edf8572f1325a518ab9c997d94f4f2a410ea6fd901a8ffca1e99fdcebcb6"
    },
    {
      "path": "calibration/frames/frame_15.png",
      "sha256": "3c64ea875eee1310f534894d7fbf8b85406183d286a9b9790d1558c1b72ecedd"
    },
    {
      "path": "calibration/frames/frame_16.png",
      "sha256": "2c9bacae21a087bc10543f47e03ec6bdbb963ca21c23d0a2fd7ca352a4d2fb93"
    },
    {
      "path": "calibration/frames/frame_17.jpg",
      "sha256": "ca84ad72ce69f07ee2d1f5a2ddb19a91c09c6cac21354fba25e424f087f2383d"
    },
    {
      "path": "calibration/frames/frame_18.png",
      "sha256": "7ce2bed895f3210a75a7de57309d369c625f678ea4a7628fe4326ba98a2f54fd"
    },
    {
      "path": "calibration/frames/frame_19.png",
      "sha256": "66ccb9e3515c76923d78e90f4a6f65a448e5ff3dddb34f24030863df85c2d028"
    },
    {
      "path": "calibration/frames/frame_20.png",
      "sha256": "d84e68cd15765820ff57e818b9e2679d1e9631f786fdd7499c5082bd6d0a9026"
    },
    {
      "path": "calibration/frames/frame_21.jpg",
      "sha256": "12696ce164c5c9172216260774a12d51520291ab334d0d6c44a34d58d2caf385"
    },
    {
      "path": "calibration/frames/frame_22.png",
      "sha256": "4cdc7834124b9d3c55eb669112f5fe2720121c4e38c346eb6fcd37eadbd7bc81"
    },
    {
      "path": "calibration/frames/frame_23.png",
      "sha256": "7dae4feed7532e47a1e9a7f007c2ed1f5d13284e9548d8ee30603f09db7f2809"
    },
    {
      "path": "calibration/frames/frame_24.png",
      "sha256": "3185140d65dac0f035bf4f4a6d035fb4f4fd5e943a2d9941902994249b034b1e"
    },
    {
      "path": "calibration/frames/frame_25.jpg",
      "sha256": "00269a573d9ba9d5a02cd1da2c59dfc6be70d1c3c5b8bef5f6120bb42df4a9de"
    },
    {
      "path": "calibration/frames/frame_26.png",
      "sha256": "f78103ae1f839ec1ad65c139c370d9356fc2a707dae8da8ad5cd40c169b3b702"
    },
    {
      "path": "calibration/frames/frame_27.png",
      "sha256": "ce425432120118108d228366d4d6741f34fca9e57b7970742286df5012331889"
    },
    {
      "path": "calibration/frames/frame_28.png",
      "sha256": "a4c058efb479d39d447967291d2ae7b5a2a7a8a88c5af1133313f53c94356e20"
    },
    {
      "path": "calibration/frames/frame_29.jpg",
      "sha256": "226073e7ef318039350c4c8aaf733afbf367f4e705d18d2e32d1d3834329cb97"
    },
    {
      "path": "calibration/frames/frame_30.png",
      "sha256": "5c11c088aeee50ff12e5bc9e9df41c74af7a55ac6d30954bfa42f745f0b13a60"
    },
    {
      "path": "calibration/frames/frame_31.png",
      "sha256": "2152d8dc373484682237e599d4230d1dcd8af86cfa49bd5676d85d751582d6d3"
    },
    {
      "path": "calibration/frames/frame_32.png",
      "sha256": "865a291b905a3b55ca758efa9486365ccc5d2a5f00981f98b6cb8dec49942999"
    },
    {
      "path": "calibration/labels.json",
      "sha256": "0fb05b1c5a1e98dc9ec0f8e793cffb653d2be898dda94ce95429543e7cbcd8e0"
    },
    {
      "path": "config.json",
      "sha256": "798f1d1fe8ef5d004bdbd453b242f4955936b1665129cfea85f1f4b946a69246"
    },
    {
      "path": "demo/different_character.png",
      "sha256": "ee350ad286f68785a9c8dc94d4c6243ea0a6e881e0c9a37b70c43c0deb9ba46c"
    },
    {
      "path": "demo/known_second_character.jpg",
      "sha256": "f89c92a358e63a8f9d9b7f902529d32b5f338dd0a9ca85dd8ee225e8ac184aa8"
    },
    {
      "path": "demo/same_character_pose.png",
      "sha256": "ac1308a76e6231ab5dd75ba0f13ab9136633e5ea641bc5cce64f738d44c70996"
    },
    {
      "path": "demo/wrong_costume.png",
      "sha256": "7e47c4131e9d92123d1029afe53e7270d5a99714e0f02b785f9cf63a7e1565ac"
    },
    {
      "path": "evaluation/frames/frame_01.jpg",
      "sha256": "c0c0c49430b91a98cf4a592e80eb35c163a92533191b847b20dc17799c645bb6"
    },
    {
      "path": "evaluation/frames/frame_02.png",
      "sha256": "307200b5426cdfc2e39e322cc0f19505e611f7c16aa8b87e798c2fdcbeb54dfb"
    },
    {
      "path": "evaluation/frames/frame_03.png",
      "sha256": "f23bab71d4f9ade730b7f2c497a7d9d2de15550db020007765722aeb0adf5911"
    },
    {
      "path": "evaluation/frames/frame_04.png",
      "sha256": "a1e93dbbe4debb2a87d90519e29be234deb4b1028be9485b6d4f3110a357f771"
    },
    {
      "path": "evaluation/frames/frame_05.jpg",
      "sha256": "b0f0a7db668dad2c3c5cded9f1f98e5375b489bfbc783b01d257f1165df61b0c"
    },
    {
      "path": "evaluation/frames/frame_06.png",
      "sha256": "951b951dae64e1357f8af9e68f86cb9723fe32c300080b0048ac7319123fe350"
    },
    {
      "path": "evaluation/frames/frame_07.png",
      "sha256": "41941c5be8d63847964605f33f36a3207b44d75bc78895fa363c5f8008f7285b"
    },
    {
      "path": "evaluation/frames/frame_08.png",
      "sha256": "194f5c587e92cf1551d6a88c9ca83c48e3f18e81c91308a234515bc2e2ffed01"
    },
    {
      "path": "evaluation/frames/frame_09.jpg",
      "sha256": "349d192bee14e9b5b6bf441ca71a8c64c741a2982b97bae866df6618213edf62"
    },
    {
      "path": "evaluation/frames/frame_10.png",
      "sha256": "b0ceb8f98a7a882c3db4dfe90f8811fa357201505e10b2a0b492a7ffb5c59372"
    },
    {
      "path": "evaluation/frames/frame_11.png",
      "sha256": "916cebd3e371257dea4225599e61383b93e056cb0442cdaecefee798a72dab08"
    },
    {
      "path": "evaluation/frames/frame_12.png",
      "sha256": "6016212cc432ee8c6b49dd6e6d2b77f62c1897fd31642c090cb42fd7840032c6"
    },
    {
      "path": "evaluation/frames/frame_13.jpg",
      "sha256": "f0c49d10c89eee727d2a6c19be2161ecdaa0008faa7ce429cf18aa50a44df0d2"
    },
    {
      "path": "evaluation/frames/frame_14.png",
      "sha256": "37a8e4c12ddbfc2e9ca5a84aaea3b0631e8aa6952b76760f3a753619a24c8ab3"
    },
    {
      "path": "evaluation/frames/frame_15.png",
      "sha256": "86a80f7804cab8ed22319feb76c3cb849924b21dd6cbe7fb9a3ee81305359555"
    },
    {
      "path": "evaluation/frames/frame_16.png",
      "sha256": "310da005d89afc67b25820462fb4a0c4cd1a804f9adb3a72be528580492815ab"
    },
    {
      "path": "evaluation/frames/frame_17.jpg",
      "sha256": "08acdde719994419e6295173e0575464c9fce27ce951e62d657c1be59510a94a"
    },
    {
      "path": "evaluation/frames/frame_18.png",
      "sha256": "9871f10010bc16ab7366ada765826d2784b8e08740278cc681fe2e24695a2606"
    },
    {
      "path": "evaluation/frames/frame_19.png",
      "sha256": "d2b80603693b4d1782511f98b3eeb541cd5fcef8027903c9ebd3d6605aa075f8"
    },
    {
      "path": "evaluation/frames/frame_20.png",
      "sha256": "94eb36c2e4866a9fe4f614628e877fd868bee76734c900fc49eb9032ab2eab23"
    },
    {
      "path": "evaluation/frames/frame_21.jpg",
      "sha256": "cdabe5532ffb92821d9bc87a8eb020be7b99335ae4dc2b4964669c88b15c06a1"
    },
    {
      "path": "evaluation/frames/frame_22.png",
      "sha256": "a9d083926a9c750957762d33b077cd0834b694a1a5eb44bd420c796b19d7b55f"
    },
    {
      "path": "evaluation/frames/frame_23.png",
      "sha256": "1f381f1a91f49f98955bde2ace1d17c463ac423f8718195b2fe3005ac3833fc4"
    },
    {
      "path": "evaluation/frames/frame_24.png",
      "sha256": "c40a91c8ccc4b76cc665c28add45a49f3a6f9e3d482114559a7475616d7b2a2e"
    },
    {
      "path": "evaluation/frames/frame_25.jpg",
      "sha256": "979b5f351355822257518e93fc00a06d1f0de188b7245b2714120114fe069d28"
    },
    {
      "path": "evaluation/frames/frame_26.png",
      "sha256": "b98853ad50380a49475a2bb8afe2b0b9278cf6cbdd43024ec803202fc775f736"
    },
    {
      "path": "evaluation/frames/frame_27.png",
      "sha256": "6edebd3d892a983c306e2d96e30464e2658422433f7eef80bd505a8a6a626c79"
    },
    {
      "path": "evaluation/frames/frame_28.png",
      "sha256": "786772d664dadff41d799a033022fb382680e2bed7099c92c352a9c7d89040b9"
    },
    {
      "path": "evaluation/frames/frame_29.jpg",
      "sha256": "72fbf4a24d3a03150a1b4343fe40863ecd1b73983f2fb554ffe87bcd1618a4ae"
    },
    {
      "path": "evaluation/frames/frame_30.png",
      "sha256": "d2aa2d567c4395d64f6010686f9d8aa6e85a82ce7e49c42f0199c09b21c6f2b2"
    },
    {
      "path": "evaluation/frames/frame_31.png",
      "sha256": "096a9b151894eb7076c2cc506b2f21fa4bbdc9ab77f78a937ad14de9eb4b8c3a"
    },
    {
      "path": "evaluation/frames/frame_32.png",
      "sha256": "235e37a7140e69e63a4e299f877531764d30fc92e6c98b7912bf094a97ddb4a6"
    },
    {
      "path": "evaluation/labels.json",
      "sha256": "0fb05b1c5a1e98dc9ec0f8e793cffb653d2be898dda94ce95429543e7cbcd8e0"
    },
    {
      "path": "references/Mira.png",
      "sha256": "47232971e265ff3e2bd09baefb8be582d91356229304f4e6d03cc66ee8ff71d3"
    },
    {
      "path": "references/Sol.png",
      "sha256": "646844ddb5955ba60253c61cf288b14ce46e3197cf651cb9d450f0c8d9deec6c"
    },
    {
      "path": "unsupported/blank.png",
      "sha256": "f5d1ffd4cf9c1e157bc66c06b87af9133c9f150fcfd4194b0d43162b06b78578"
    },
    {
      "path": "unsupported/marked_profile.png",
      "sha256": "47232971e265ff3e2bd09baefb8be582d91356229304f4e6d03cc66ee8ff71d3"
    },
    {
      "path": "unsupported/occluded.png",
      "sha256": "fca15d282ce24bfaa9236b7863eb14545c8cd77aa3c53b918a699d978b5af72d"
    },
    {
      "path": "unsupported/severe_lighting.png",
      "sha256": "2e7fec6ad2692402372536d9f2ca5754e48d70fb14776c2c11b5c8dfa919ef70"
    },
    {
      "path": "unsupported-config.json",
      "sha256": "4a3c422007b9d3e219b47a6faf8467a6654577e2f5cc45db38d62ffbf17001ea"
    },
    {
      "path": "verification/frames/frame_01.jpg",
      "sha256": "2743ce65b568cba12fdfd5199553801359470b5588295cd1e8feda479477a659"
    },
    {
      "path": "verification/frames/frame_02.png",
      "sha256": "69e7f5eb8248237fb408063d25c38c3f52de5ae41ddb127ad7e6d8a35f4067c2"
    },
    {
      "path": "verification/frames/frame_03.png",
      "sha256": "c76c6135cf8c25cca4876deba167d37dfa5950d8ab2c9189a047ab97c2407e0c"
    },
    {
      "path": "verification/frames/frame_04.png",
      "sha256": "406ab21ff101c8c37473353ec7d3e09aea8ad7808d6e34bca3bc4f44b760faed"
    },
    {
      "path": "verification/frames/frame_05.jpg",
      "sha256": "634731a21b539fcea7e068f3f7a231eac4b0a896e749edb65a79fa0a907fbb94"
    },
    {
      "path": "verification/frames/frame_06.png",
      "sha256": "8dadfa1899dc6670f0eff596d114039349a83822c7f969a2c6ae8e940a12922a"
    },
    {
      "path": "verification/frames/frame_07.png",
      "sha256": "5a28503260165aaa2821ff916ae0d70b0d5550a651e68ed4309c040360960120"
    },
    {
      "path": "verification/frames/frame_08.png",
      "sha256": "c3722822fdbd25632d446c2eae2948da7d2f761054b8956b46e920b9fb7fc26d"
    },
    {
      "path": "verification/frames/frame_09.jpg",
      "sha256": "be8e154116b1d94cd4dba16967650b591a2c630d7c64bb5be18fe4cf92f2aefa"
    },
    {
      "path": "verification/frames/frame_10.png",
      "sha256": "e044f7671ccfc108791afa3feac50f0c3a72d91e6e786200d663cdaf9049c761"
    },
    {
      "path": "verification/frames/frame_11.png",
      "sha256": "c59bb70bf796c00232a72be194874ca2a5503b41607e745aae6570077b7bbc47"
    },
    {
      "path": "verification/frames/frame_12.png",
      "sha256": "d50545697950100f54a0e78e9ad9f9f1dfbea3971442503d7475108f825d646b"
    },
    {
      "path": "verification/frames/frame_13.jpg",
      "sha256": "b765df2849cebfe19c453216046879d494d027ece39b570af6768a1a4319b378"
    },
    {
      "path": "verification/frames/frame_14.png",
      "sha256": "d8a2e598abf0188974dd4a06538c8d536c72192730ac7b383a8d07ed48562fd4"
    },
    {
      "path": "verification/frames/frame_15.png",
      "sha256": "0656d143ec7e310d7e7e9eea7c4dc293e547ec2bd9933c4e5601d0f1e967b641"
    },
    {
      "path": "verification/frames/frame_16.png",
      "sha256": "2840ff93f370f54cdd0da62c05bd954b9f5d7ebb5a05e8cdb0dc44aeb2f0e296"
    },
    {
      "path": "verification/frames/frame_17.jpg",
      "sha256": "8c254803167a48d10f98b5d12e21d609f7e4395f2d1f635365b8af967a8cc7c4"
    },
    {
      "path": "verification/frames/frame_18.png",
      "sha256": "6b7b634a9952e401c731e1c5c8a1fb5a0a5c39330b2929e3f8869d9dd4d743fd"
    },
    {
      "path": "verification/frames/frame_19.png",
      "sha256": "9acfc77f3e7f31885b80b38f5cc05ef86fae7b48f3cb336bb85224099ef781ae"
    },
    {
      "path": "verification/frames/frame_20.png",
      "sha256": "17e35dd1fa3f5913de4172aa644f327fe457eff6f2e2e7a4028e795825960aff"
    },
    {
      "path": "verification/frames/frame_21.jpg",
      "sha256": "8a081011bd251628fadd802a96f9e8554ffe8fc012a402bade0bfb585e0f9cd4"
    },
    {
      "path": "verification/frames/frame_22.png",
      "sha256": "fb19e94f96d318f16037071ef18b375d04659d9246f6d9842e3fb46b1d56c3ea"
    },
    {
      "path": "verification/frames/frame_23.png",
      "sha256": "d92fab835c9a795cac0412496acd627ef8c076c63e214f2c3d57482d20a8e45f"
    },
    {
      "path": "verification/frames/frame_24.png",
      "sha256": "1a6a28dbbbe443f186633cf64da9e421d338a7071bf547969d95e3067d947d63"
    },
    {
      "path": "verification/frames/frame_25.jpg",
      "sha256": "1b5d74f86e1d61b4dd2ad09ed715a3b2806a1a75a179a463b04c473bad4f0519"
    },
    {
      "path": "verification/frames/frame_26.png",
      "sha256": "4567cffeb37bcda926a81ee520cce7741cf32042f104f70494521a7c541c2e56"
    },
    {
      "path": "verification/frames/frame_27.png",
      "sha256": "d29cacd8b35302f9f4bb44b00f8a94d736258b575fc9d260ec106b2e5ff0704a"
    },
    {
      "path": "verification/frames/frame_28.png",
      "sha256": "1c83cb0b76938661287f57c06791c50c0a9f769265ab207c5adb0cadcaef29fb"
    },
    {
      "path": "verification/frames/frame_29.jpg",
      "sha256": "bc12cbb942ba4b19a3cfa016f2494037849042640f8e133c89b533e4a456793b"
    },
    {
      "path": "verification/frames/frame_30.png",
      "sha256": "237695b13c90ee8b87e3c9a838c93ee0d121ab05edce7cbe2f45dc74186ffa32"
    },
    {
      "path": "verification/frames/frame_31.png",
      "sha256": "aa10c895e089340fff690f17d71bb80adfd5bdd8b012f4224c829f889878cbd9"
    },
    {
      "path": "verification/frames/frame_32.png",
      "sha256": "24cb42f033774549b695d5da3c0ca5b502dbe09465113c18214d6610833825d6"
    },
    {
      "path": "verification/labels.json",
      "sha256": "0fb05b1c5a1e98dc9ec0f8e793cffb653d2be898dda94ce95429543e7cbcd8e0"
    }
  ]
}
````

## File: sample-output/calibration.json
````json
{
  "recommended_threshold": 0.8,
  "results": [
    {
      "threshold": 0.6,
      "accuracy": 0.4375,
      "correct": 14,
      "total": 32,
      "false_pass_count": 18,
      "false_flag_count": 0,
      "match_count": 14,
      "mismatch_count": 18,
      "false_pass_rate": 1.0,
      "false_flag_rate": 0.0
    },
    {
      "threshold": 0.65,
      "accuracy": 0.4375,
      "correct": 14,
      "total": 32,
      "false_pass_count": 18,
      "false_flag_count": 0,
      "match_count": 14,
      "mismatch_count": 18,
      "false_pass_rate": 1.0,
      "false_flag_rate": 0.0
    },
    {
      "threshold": 0.7,
      "accuracy": 0.625,
      "correct": 20,
      "total": 32,
      "false_pass_count": 12,
      "false_flag_count": 0,
      "match_count": 14,
      "mismatch_count": 18,
      "false_pass_rate": 0.6666666666666666,
      "false_flag_rate": 0.0
    },
    {
      "threshold": 0.75,
      "accuracy": 0.71875,
      "correct": 23,
      "total": 32,
      "false_pass_count": 9,
      "false_flag_count": 0,
      "match_count": 14,
      "mismatch_count": 18,
      "false_pass_rate": 0.5,
      "false_flag_rate": 0.0
    },
    {
      "threshold": 0.8,
      "accuracy": 1.0,
      "correct": 32,
      "total": 32,
      "false_pass_count": 0,
      "false_flag_count": 0,
      "match_count": 14,
      "mismatch_count": 18,
      "false_pass_rate": 0.0,
      "false_flag_rate": 0.0
    },
    {
      "threshold": 0.85,
      "accuracy": 1.0,
      "correct": 32,
      "total": 32,
      "false_pass_count": 0,
      "false_flag_count": 0,
      "match_count": 14,
      "mismatch_count": 18,
      "false_pass_rate": 0.0,
      "false_flag_rate": 0.0
    },
    {
      "threshold": 0.9,
      "accuracy": 0.875,
      "correct": 28,
      "total": 32,
      "false_pass_count": 0,
      "false_flag_count": 4,
      "match_count": 14,
      "mismatch_count": 18,
      "false_pass_rate": 0.0,
      "false_flag_rate": 0.2857142857142857
    },
    {
      "threshold": 0.95,
      "accuracy": 0.78125,
      "correct": 25,
      "total": 32,
      "false_pass_count": 0,
      "false_flag_count": 7,
      "match_count": 14,
      "mismatch_count": 18,
      "false_pass_rate": 0.0,
      "false_flag_rate": 0.5
    }
  ],
  "selection_rule": "calibration accuracy; fewer false passes; fewer false flags; nearest default",
  "scope": "this labeled calibration set only; independently evaluate on held-out images"
}
````

## File: sample-output/evaluation.json
````json
{
  "threshold": 0.8,
  "accuracy": 1.0,
  "correct": 32,
  "total": 32,
  "false_pass_count": 0,
  "false_flag_count": 0,
  "match_count": 14,
  "mismatch_count": 18,
  "false_pass_rate": 0.0,
  "false_flag_rate": 0.0
}
````

## File: sample-output/demo/report.json
````json
[
  {
    "frame": "different_character.png",
    "best_character": "Mira",
    "face_similarity": 0.688569,
    "costume_similarity": 0.972223,
    "score": 0.688569,
    "decision": "review",
    "flagged": true,
    "reason": "face similarity below threshold",
    "threshold": 0.8,
    "review_required": false,
    "comparisons": [
      {
        "character": "Mira",
        "face_similarity": 0.688569,
        "costume_similarity": 0.972223,
        "costume_colour_similarity": 0.946171,
        "costume_pattern_similarity": 0.998991,
        "character_score": 0.773665
      },
      {
        "character": "Sol",
        "face_similarity": 0.701828,
        "costume_similarity": 0.534735,
        "costume_colour_similarity": 0.3653,
        "costume_pattern_similarity": 0.78276,
        "character_score": 0.6517
      }
    ]
  },
  {
    "frame": "wrong_costume.png",
    "best_character": "Mira",
    "face_similarity": 0.900615,
    "costume_similarity": 0.749847,
    "score": 0.749847,
    "decision": "review",
    "flagged": true,
    "reason": "costume similarity below threshold",
    "threshold": 0.8,
    "review_required": false,
    "comparisons": [
      {
        "character": "Mira",
        "face_similarity": 0.900615,
        "costume_similarity": 0.749847,
        "costume_colour_similarity": 0.563242,
        "costume_pattern_similarity": 0.998277,
        "character_score": 0.855385
      },
      {
        "character": "Sol",
        "face_similarity": 0.671047,
        "costume_similarity": 0.686319,
        "costume_colour_similarity": 0.601476,
        "costume_pattern_similarity": 0.783129,
        "character_score": 0.675629
      }
    ]
  },
  {
    "frame": "same_character_pose.png",
    "best_character": "Mira",
    "face_similarity": 0.900615,
    "costume_similarity": 0.988659,
    "score": 0.900615,
    "decision": "pass",
    "flagged": false,
    "reason": "both regions meet threshold",
    "threshold": 0.8,
    "review_required": false,
    "comparisons": [
      {
        "character": "Mira",
        "face_similarity": 0.900615,
        "costume_similarity": 0.988659,
        "costume_colour_similarity": 0.984073,
        "costume_pattern_similarity": 0.993267,
        "character_score": 0.927028
      },
      {
        "character": "Sol",
        "face_similarity": 0.671047,
        "costume_similarity": 0.553982,
        "costume_colour_similarity": 0.388445,
        "costume_pattern_similarity": 0.790064,
        "character_score": 0.635928
      }
    ]
  },
  {
    "frame": "known_second_character.jpg",
    "best_character": "Sol",
    "face_similarity": 0.95288,
    "costume_similarity": 0.936966,
    "score": 0.936966,
    "decision": "pass",
    "flagged": false,
    "reason": "both regions meet threshold",
    "threshold": 0.8,
    "review_required": false,
    "comparisons": [
      {
        "character": "Sol",
        "face_similarity": 0.95288,
        "costume_similarity": 0.936966,
        "costume_colour_similarity": 0.960294,
        "costume_pattern_similarity": 0.914205,
        "character_score": 0.948106
      },
      {
        "character": "Mira",
        "face_similarity": 0.722045,
        "costume_similarity": 0.603926,
        "costume_colour_similarity": 0.419552,
        "costume_pattern_similarity": 0.869325,
        "character_score": 0.686609
      }
    ]
  }
]
````

## File: sample-output/demo/report.csv
````csv
frame,best_character,face_similarity,costume_similarity,score,decision,flagged,reason
different_character.png,Mira,0.688569,0.972223,0.688569,review,True,face similarity below threshold
wrong_costume.png,Mira,0.900615,0.749847,0.749847,review,True,costume similarity below threshold
same_character_pose.png,Mira,0.900615,0.988659,0.900615,pass,False,both regions meet threshold
known_second_character.jpg,Sol,0.95288,0.936966,0.936966,pass,False,both regions meet threshold
````

## File: development/initial-metrics.json
````json
{
  "observed_at": "2026-12-16T07:39:46.421340+00:00",
  "revision": "initial_phash_costume",
  "source_sha256": "6c27aac0a889cda2c80f64b66d7fbee5e44fda826b1aff6d81c61d8423af288b",
  "calibration": {
    "threshold": 0.85,
    "accuracy": 0.90625,
    "correct": 29,
    "total": 32,
    "false_pass_count": 0,
    "false_flag_count": 3,
    "match_count": 14,
    "mismatch_count": 18,
    "false_pass_rate": 0.0,
    "false_flag_rate": 0.21428571428571427
  },
  "evaluation": {
    "threshold": 0.85,
    "accuracy": 0.875,
    "correct": 28,
    "total": 32,
    "false_pass_count": 0,
    "false_flag_count": 4,
    "match_count": 14,
    "mismatch_count": 18,
    "false_pass_rate": 0.0,
    "false_flag_rate": 0.2857142857142857
  },
  "target_met": false,
  "evaluation_was_inspected_for_development": true,
  "planned_correction": "Use orientation/density statistics for costume patterns; preserve all original images and labels; add a fixed-seed verification set before the correction"
}
````

## File: development/corrected-metrics.json
````json
{
  "observed_at": "2026-12-16T07:49:29.684324+00:00",
  "revision": "costume_gradient_orientation_density",
  "source_sha256": "25e519947cf6c3a6517f5f874a64d5d17c77b14a30727e1c48a31719e0ad5107",
  "calibration": {
    "threshold": 0.8,
    "accuracy": 1.0,
    "correct": 32,
    "total": 32,
    "false_pass_count": 0,
    "false_flag_count": 0,
    "match_count": 14,
    "mismatch_count": 18,
    "false_pass_rate": 0.0,
    "false_flag_rate": 0.0
  },
  "evaluation": {
    "threshold": 0.8,
    "accuracy": 1.0,
    "correct": 32,
    "total": 32,
    "false_pass_count": 0,
    "false_flag_count": 0,
    "match_count": 14,
    "mismatch_count": 18,
    "false_pass_rate": 0.0,
    "false_flag_rate": 0.0
  },
  "evaluation_used_for_development": true,
  "original_images_changed": false,
  "unmeasured_verification_seed": 76129
}
````

## File: development/initial-input-manifest.json
````json
{
  "generator": "generate_samples.py",
  "seeds": {
    "calibration": 31871,
    "evaluation": 92083
  },
  "split_sizes": {
    "calibration": 32,
    "evaluation": 32
  },
  "provenance": "Original geometric shapes rendered by this source; no external images, fonts, copyrighted character art or model weights",
  "scope": "controlled aligned frontal cartoon family; body poses and modest position/lighting variation; no claim of real-world generalisation",
  "files": [
    {
      "path": "calibration/frames/frame_01.jpg",
      "sha256": "3973716052f7f50877aa5eb913e488a4e5b0bdce561f21ac6371290c81ebf905"
    },
    {
      "path": "calibration/frames/frame_02.png",
      "sha256": "71eca0645c38e33cb87ff3a578880c8a1018f15376f5e6b7e101a7432ca3a773"
    },
    {
      "path": "calibration/frames/frame_03.png",
      "sha256": "a114e8d5f85a8a837216d12f302e9661114a3a4530053771d85fee4d9ae5c3bc"
    },
    {
      "path": "calibration/frames/frame_04.png",
      "sha256": "a55d34e8ad8318ca58fc57c01bef246078b58469a03b7befeee76cc49443ec67"
    },
    {
      "path": "calibration/frames/frame_05.jpg",
      "sha256": "3e80c5e00909d18f31d12a68df4aaa737846820de2753c92124898bb0345dc47"
    },
    {
      "path": "calibration/frames/frame_06.png",
      "sha256": "fc336a1cb6b7d4361be7af1ed59e96f89cbd4682e17d098c7e222ef077160bd1"
    },
    {
      "path": "calibration/frames/frame_07.png",
      "sha256": "3bb60b5a8bfc63adcf712b300d9abbcf99bd6ff57fde31b56aab5b9a362d9c60"
    },
    {
      "path": "calibration/frames/frame_08.png",
      "sha256": "1aff74edde6fc12e5dd2ee0f62a8da68f518a922548b41bb4b19ea2804f4508c"
    },
    {
      "path": "calibration/frames/frame_09.jpg",
      "sha256": "bd8fba25d983594c0ef84ddc0e6bb6ea15fac132d2db92bd4f7cff840f3fe932"
    },
    {
      "path": "calibration/frames/frame_10.png",
      "sha256": "d09926ab112d1ef950e5e21a9fd97fb7b98da4cc71f0880d0814767d1da6fc07"
    },
    {
      "path": "calibration/frames/frame_11.png",
      "sha256": "78abb3381c7b7863410ce4a1497c1d17fe589b337b700a4317ed47041eba35b2"
    },
    {
      "path": "calibration/frames/frame_12.png",
      "sha256": "ebe7b234aaa55c5d7e43aa1e7a623f273463e02f30dd2341a38adb3bebd7ef38"
    },
    {
      "path": "calibration/frames/frame_13.jpg",
      "sha256": "5164de25fe13f1a0a683ffde3113175e70942d5ecae4502f4d150b7303069003"
    },
    {
      "path": "calibration/frames/frame_14.png",
      "sha256": "90d8edf8572f1325a518ab9c997d94f4f2a410ea6fd901a8ffca1e99fdcebcb6"
    },
    {
      "path": "calibration/frames/frame_15.png",
      "sha256": "3c64ea875eee1310f534894d7fbf8b85406183d286a9b9790d1558c1b72ecedd"
    },
    {
      "path": "calibration/frames/frame_16.png",
      "sha256": "2c9bacae21a087bc10543f47e03ec6bdbb963ca21c23d0a2fd7ca352a4d2fb93"
    },
    {
      "path": "calibration/frames/frame_17.jpg",
      "sha256": "ca84ad72ce69f07ee2d1f5a2ddb19a91c09c6cac21354fba25e424f087f2383d"
    },
    {
      "path": "calibration/frames/frame_18.png",
      "sha256": "7ce2bed895f3210a75a7de57309d369c625f678ea4a7628fe4326ba98a2f54fd"
    },
    {
      "path": "calibration/frames/frame_19.png",
      "sha256": "66ccb9e3515c76923d78e90f4a6f65a448e5ff3dddb34f24030863df85c2d028"
    },
    {
      "path": "calibration/frames/frame_20.png",
      "sha256": "d84e68cd15765820ff57e818b9e2679d1e9631f786fdd7499c5082bd6d0a9026"
    },
    {
      "path": "calibration/frames/frame_21.jpg",
      "sha256": "12696ce164c5c9172216260774a12d51520291ab334d0d6c44a34d58d2caf385"
    },
    {
      "path": "calibration/frames/frame_22.png",
      "sha256": "4cdc7834124b9d3c55eb669112f5fe2720121c4e38c346eb6fcd37eadbd7bc81"
    },
    {
      "path": "calibration/frames/frame_23.png",
      "sha256": "7dae4feed7532e47a1e9a7f007c2ed1f5d13284e9548d8ee30603f09db7f2809"
    },
    {
      "path": "calibration/frames/frame_24.png",
      "sha256": "3185140d65dac0f035bf4f4a6d035fb4f4fd5e943a2d9941902994249b034b1e"
    },
    {
      "path": "calibration/frames/frame_25.jpg",
      "sha256": "00269a573d9ba9d5a02cd1da2c59dfc6be70d1c3c5b8bef5f6120bb42df4a9de"
    },
    {
      "path": "calibration/frames/frame_26.png",
      "sha256": "f78103ae1f839ec1ad65c139c370d9356fc2a707dae8da8ad5cd40c169b3b702"
    },
    {
      "path": "calibration/frames/frame_27.png",
      "sha256": "ce425432120118108d228366d4d6741f34fca9e57b7970742286df5012331889"
    },
    {
      "path": "calibration/frames/frame_28.png",
      "sha256": "a4c058efb479d39d447967291d2ae7b5a2a7a8a88c5af1133313f53c94356e20"
    },
    {
      "path": "calibration/frames/frame_29.jpg",
      "sha256": "226073e7ef318039350c4c8aaf733afbf367f4e705d18d2e32d1d3834329cb97"
    },
    {
      "path": "calibration/frames/frame_30.png",
      "sha256": "5c11c088aeee50ff12e5bc9e9df41c74af7a55ac6d30954bfa42f745f0b13a60"
    },
    {
      "path": "calibration/frames/frame_31.png",
      "sha256": "2152d8dc373484682237e599d4230d1dcd8af86cfa49bd5676d85d751582d6d3"
    },
    {
      "path": "calibration/frames/frame_32.png",
      "sha256": "865a291b905a3b55ca758efa9486365ccc5d2a5f00981f98b6cb8dec49942999"
    },
    {
      "path": "calibration/labels.json",
      "sha256": "0fb05b1c5a1e98dc9ec0f8e793cffb653d2be898dda94ce95429543e7cbcd8e0"
    },
    {
      "path": "config.json",
      "sha256": "798f1d1fe8ef5d004bdbd453b242f4955936b1665129cfea85f1f4b946a69246"
    },
    {
      "path": "demo/different_character.png",
      "sha256": "ee350ad286f68785a9c8dc94d4c6243ea0a6e881e0c9a37b70c43c0deb9ba46c"
    },
    {
      "path": "demo/known_second_character.jpg",
      "sha256": "f89c92a358e63a8f9d9b7f902529d32b5f338dd0a9ca85dd8ee225e8ac184aa8"
    },
    {
      "path": "demo/same_character_pose.png",
      "sha256": "ac1308a76e6231ab5dd75ba0f13ab9136633e5ea641bc5cce64f738d44c70996"
    },
    {
      "path": "demo/wrong_costume.png",
      "sha256": "7e47c4131e9d92123d1029afe53e7270d5a99714e0f02b785f9cf63a7e1565ac"
    },
    {
      "path": "evaluation/frames/frame_01.jpg",
      "sha256": "c0c0c49430b91a98cf4a592e80eb35c163a92533191b847b20dc17799c645bb6"
    },
    {
      "path": "evaluation/frames/frame_02.png",
      "sha256": "307200b5426cdfc2e39e322cc0f19505e611f7c16aa8b87e798c2fdcbeb54dfb"
    },
    {
      "path": "evaluation/frames/frame_03.png",
      "sha256": "f23bab71d4f9ade730b7f2c497a7d9d2de15550db020007765722aeb0adf5911"
    },
    {
      "path": "evaluation/frames/frame_04.png",
      "sha256": "a1e93dbbe4debb2a87d90519e29be234deb4b1028be9485b6d4f3110a357f771"
    },
    {
      "path": "evaluation/frames/frame_05.jpg",
      "sha256": "b0f0a7db668dad2c3c5cded9f1f98e5375b489bfbc783b01d257f1165df61b0c"
    },
    {
      "path": "evaluation/frames/frame_06.png",
      "sha256": "951b951dae64e1357f8af9e68f86cb9723fe32c300080b0048ac7319123fe350"
    },
    {
      "path": "evaluation/frames/frame_07.png",
      "sha256": "41941c5be8d63847964605f33f36a3207b44d75bc78895fa363c5f8008f7285b"
    },
    {
      "path": "evaluation/frames/frame_08.png",
      "sha256": "194f5c587e92cf1551d6a88c9ca83c48e3f18e81c91308a234515bc2e2ffed01"
    },
    {
      "path": "evaluation/frames/frame_09.jpg",
      "sha256": "349d192bee14e9b5b6bf441ca71a8c64c741a2982b97bae866df6618213edf62"
    },
    {
      "path": "evaluation/frames/frame_10.png",
      "sha256": "b0ceb8f98a7a882c3db4dfe90f8811fa357201505e10b2a0b492a7ffb5c59372"
    },
    {
      "path": "evaluation/frames/frame_11.png",
      "sha256": "916cebd3e371257dea4225599e61383b93e056cb0442cdaecefee798a72dab08"
    },
    {
      "path": "evaluation/frames/frame_12.png",
      "sha256": "6016212cc432ee8c6b49dd6e6d2b77f62c1897fd31642c090cb42fd7840032c6"
    },
    {
      "path": "evaluation/frames/frame_13.jpg",
      "sha256": "f0c49d10c89eee727d2a6c19be2161ecdaa0008faa7ce429cf18aa50a44df0d2"
    },
    {
      "path": "evaluation/frames/frame_14.png",
      "sha256": "37a8e4c12ddbfc2e9ca5a84aaea3b0631e8aa6952b76760f3a753619a24c8ab3"
    },
    {
      "path": "evaluation/frames/frame_15.png",
      "sha256": "86a80f7804cab8ed22319feb76c3cb849924b21dd6cbe7fb9a3ee81305359555"
    },
    {
      "path": "evaluation/frames/frame_16.png",
      "sha256": "310da005d89afc67b25820462fb4a0c4cd1a804f9adb3a72be528580492815ab"
    },
    {
      "path": "evaluation/frames/frame_17.jpg",
      "sha256": "08acdde719994419e6295173e0575464c9fce27ce951e62d657c1be59510a94a"
    },
    {
      "path": "evaluation/frames/frame_18.png",
      "sha256": "9871f10010bc16ab7366ada765826d2784b8e08740278cc681fe2e24695a2606"
    },
    {
      "path": "evaluation/frames/frame_19.png",
      "sha256": "d2b80603693b4d1782511f98b3eeb541cd5fcef8027903c9ebd3d6605aa075f8"
    },
    {
      "path": "evaluation/frames/frame_20.png",
      "sha256": "94eb36c2e4866a9fe4f614628e877fd868bee76734c900fc49eb9032ab2eab23"
    },
    {
      "path": "evaluation/frames/frame_21.jpg",
      "sha256": "cdabe5532ffb92821d9bc87a8eb020be7b99335ae4dc2b4964669c88b15c06a1"
    },
    {
      "path": "evaluation/frames/frame_22.png",
      "sha256": "a9d083926a9c750957762d33b077cd0834b694a1a5eb44bd420c796b19d7b55f"
    },
    {
      "path": "evaluation/frames/frame_23.png",
      "sha256": "1f381f1a91f49f98955bde2ace1d17c463ac423f8718195b2fe3005ac3833fc4"
    },
    {
      "path": "evaluation/frames/frame_24.png",
      "sha256": "c40a91c8ccc4b76cc665c28add45a49f3a6f9e3d482114559a7475616d7b2a2e"
    },
    {
      "path": "evaluation/frames/frame_25.jpg",
      "sha256": "979b5f351355822257518e93fc00a06d1f0de188b7245b2714120114fe069d28"
    },
    {
      "path": "evaluation/frames/frame_26.png",
      "sha256": "b98853ad50380a49475a2bb8afe2b0b9278cf6cbdd43024ec803202fc775f736"
    },
    {
      "path": "evaluation/frames/frame_27.png",
      "sha256": "6edebd3d892a983c306e2d96e30464e2658422433f7eef80bd505a8a6a626c79"
    },
    {
      "path": "evaluation/frames/frame_28.png",
      "sha256": "786772d664dadff41d799a033022fb382680e2bed7099c92c352a9c7d89040b9"
    },
    {
      "path": "evaluation/frames/frame_29.jpg",
      "sha256": "72fbf4a24d3a03150a1b4343fe40863ecd1b73983f2fb554ffe87bcd1618a4ae"
    },
    {
      "path": "evaluation/frames/frame_30.png",
      "sha256": "d2aa2d567c4395d64f6010686f9d8aa6e85a82ce7e49c42f0199c09b21c6f2b2"
    },
    {
      "path": "evaluation/frames/frame_31.png",
      "sha256": "096a9b151894eb7076c2cc506b2f21fa4bbdc9ab77f78a937ad14de9eb4b8c3a"
    },
    {
      "path": "evaluation/frames/frame_32.png",
      "sha256": "235e37a7140e69e63a4e299f877531764d30fc92e6c98b7912bf094a97ddb4a6"
    },
    {
      "path": "evaluation/labels.json",
      "sha256": "0fb05b1c5a1e98dc9ec0f8e793cffb653d2be898dda94ce95429543e7cbcd8e0"
    },
    {
      "path": "references/Mira.png",
      "sha256": "47232971e265ff3e2bd09baefb8be582d91356229304f4e6d03cc66ee8ff71d3"
    },
    {
      "path": "references/Sol.png",
      "sha256": "646844ddb5955ba60253c61cf288b14ce46e3197cf651cb9d450f0c8d9deec6c"
    },
    {
      "path": "unsupported/blank.png",
      "sha256": "f5d1ffd4cf9c1e157bc66c06b87af9133c9f150fcfd4194b0d43162b06b78578"
    },
    {
      "path": "unsupported/marked_profile.png",
      "sha256": "47232971e265ff3e2bd09baefb8be582d91356229304f4e6d03cc66ee8ff71d3"
    },
    {
      "path": "unsupported/occluded.png",
      "sha256": "fca15d282ce24bfaa9236b7863eb14545c8cd77aa3c53b918a699d978b5af72d"
    },
    {
      "path": "unsupported/severe_lighting.png",
      "sha256": "2e7fec6ad2692402372536d9f2ca5754e48d70fb14776c2c11b5c8dfa919ef70"
    },
    {
      "path": "unsupported-config.json",
      "sha256": "4a3c422007b9d3e219b47a6faf8467a6654577e2f5cc45db38d62ffbf17001ea"
    }
  ]
}
````

## File: development/character_qc_initial.py
````python
"""Offline appearance QC for aligned, single-character animation frames.

One dependency: Pillow. No pretrained weights, network, accounts or credentials.
The face score describes an explicitly supplied image region, not biometric ID.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from PIL import Image, ImageOps

DEFAULT_REGIONS = {"face": [0.22, 0.05, 0.78, 0.43], "costume": [0.22, 0.43, 0.78, 0.90]}
DEFAULT_THRESHOLD = 0.80
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
FIELDS = ["frame", "best_character", "face_similarity", "costume_similarity", "score", "decision", "flagged", "reason"]
COSINES = [[math.cos((2 * x + 1) * u * math.pi / 64) for x in range(32)] for u in range(8)]

class QCError(ValueError):
    """Readable input/configuration error, with no secret values echoed."""

def finite_number(value, description):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise QCError(description + " must be a finite number")
    return float(value)

def threshold_value(value):
    value = finite_number(value, "threshold")
    if not 0 <= value <= 1:
        raise QCError("threshold must be between 0 and 1")
    return value

def read_json(path):
    def reject_constant(_):
        raise QCError("nonfinite JSON number")
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject_constant)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise QCError("cannot read a valid UTF-8 JSON file") from error

def load_image(path):
    path = Path(path)
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise QCError("image must be PNG or JPG/JPEG")
    try:
        with Image.open(path) as opened:
            if opened.width < 8 or opened.height < 8 or opened.width * opened.height > 16_000_000:
                raise QCError("image must be at least 8x8 and at most 16 million pixels")
            if opened.format not in {"PNG", "JPEG"}:
                raise QCError("image content must be PNG or JPEG")
            return ImageOps.exif_transpose(opened).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        if isinstance(error, QCError):
            raise
        raise QCError("image is missing, empty, corrupt or unreadable") from error

def validate_region(value):
    if not isinstance(value, list) or len(value) != 4:
        raise QCError("each region must be four normalised coordinates")
    left, top, right, bottom = [finite_number(v, "region coordinate") for v in value]
    if not 0 <= left < right <= 1 or not 0 <= top < bottom <= 1:
        raise QCError("region coordinates must satisfy 0 <= left < right <= 1 and 0 <= top < bottom <= 1")
    return left, top, right, bottom

@dataclass
class Feature:
    mean: tuple[float, float, float]
    histogram: tuple[float, ...]
    pattern_hash: int
    usable: bool

def embedding(image, region):
    left, top, right, bottom = validate_region(list(region))
    crop = image.crop((round(left * image.width), round(top * image.height), round(right * image.width), round(bottom * image.height))).resize((64, 64))
    pixels = list(crop.get_flattened_data())
    corners = [crop.getpixel(point) for point in [(0, 0), (63, 0), (0, 63), (63, 63)]]
    background = tuple(sorted(colour[channel] for colour in corners)[1] for channel in range(3))
    # Background subtraction inside a user-supplied ROI, not a face detector.
    mask = [sum((colour[c] - background[c]) ** 2 for c in range(3)) > 25 ** 2 for colour in pixels]
    foreground = [colour for colour, keep in zip(pixels, mask) if keep]
    if len(foreground) < 0.08 * len(pixels):
        return Feature((0, 0, 0), (0,) * 24, 0, False)
    mean = tuple(sum(colour[c] for colour in foreground) / len(foreground) for c in range(3))
    histogram = [0.0] * 24
    for colour in foreground:
        for channel in range(3):
            histogram[channel * 8 + min(7, colour[channel] // 32)] += 1 / len(foreground)
    points = [(i % 64, i // 64) for i, keep in enumerate(mask) if keep]
    bounds = (min(x for x, _ in points), min(y for _, y in points), max(x for x, _ in points) + 1, max(y for _, y in points) + 1)
    grey = list(crop.crop(bounds).convert("L").resize((32, 32)).get_flattened_data())
    rows = [[sum(grey[y * 32 + x] * COSINES[u][x] for x in range(32)) for y in range(32)] for u in range(8)]
    coefficients = [round(sum(rows[u][y] * COSINES[v][y] for y in range(32)), 6) for v in range(8) for u in range(8) if (u, v) != (0, 0)]
    median = sorted(coefficients)[len(coefficients) // 2]
    pattern_hash = sum((value > median) << i for i, value in enumerate(coefficients))
    return Feature(mean, tuple(histogram), pattern_hash, True)

def similarities(first, second):
    if not first.usable or not second.usable:
        return 0.0, 0.0
    rms = math.sqrt(sum((a - b) ** 2 for a, b in zip(first.mean, second.mean)) / 3)
    mean_similarity = max(0.0, 1 - rms / 128)
    histogram_similarity = sum(math.sqrt(a * b) for a, b in zip(first.histogram, second.histogram)) / 3
    colour = min(1.0, 0.6 * mean_similarity + 0.4 * histogram_similarity)
    pattern = 1 - (first.pattern_hash ^ second.pattern_hash).bit_count() / 63
    return colour, pattern

class Matcher:
    def __init__(self, config_path):
        config_path = Path(config_path)
        config = read_json(config_path)
        if isinstance(config, dict) and config and all(isinstance(v, str) for v in config.values()):
            config = {"references": config}
        if not isinstance(config, dict):
            raise QCError("config must contain a reference map")
        if set(config) - {"references", "regions", "threshold", "review_frames", "expected_character"}:
            raise QCError("unrecognised configuration fields")
        references = config.get("references")
        if not isinstance(references, dict) or not references:
            raise QCError("empty or missing reference map")
        if any(not isinstance(name, str) or not name.strip() or not isinstance(path, str) or not path.strip() for name, path in references.items()):
            raise QCError("reference names and filenames must be nonempty strings")
        regions = config.get("regions", DEFAULT_REGIONS)
        if not isinstance(regions, dict) or set(regions) != {"face", "costume"}:
            raise QCError("regions must contain face and costume")
        self.regions = {key: validate_region(value) for key, value in regions.items()}
        self.threshold = threshold_value(config.get("threshold", DEFAULT_THRESHOLD))
        self.review_frames = config.get("review_frames", {})
        if not isinstance(self.review_frames, dict) or any(not isinstance(k, str) or not isinstance(v, list) or not v or any(not isinstance(note, str) or not note.strip() for note in v) for k, v in self.review_frames.items()):
            raise QCError("review_frames must map filenames to nonempty lists of review reasons")
        self.expected_character = config.get("expected_character")
        if self.expected_character is not None and self.expected_character not in references:
            raise QCError("expected_character must name a reference")
        self.references = {}
        for name, path in sorted(references.items()):
            try:
                image = load_image(config_path.parent / path)
                features = {key: embedding(image, region) for key, region in self.regions.items()}
                if not all(feature.usable for feature in features.values()):
                    raise QCError("reference has an empty or unusable region")
                self.references[name] = features
            except QCError as error:
                raise QCError("reference image error: " + str(error)) from error

    def compare(self, frame, threshold=None):
        frame = Path(frame)
        threshold = self.threshold if threshold is None else threshold_value(threshold)
        image = load_image(frame)
        features = {key: embedding(image, region) for key, region in self.regions.items()}
        comparisons = []
        for name, reference in self.references.items():
            face_colour, face_pattern = similarities(features["face"], reference["face"])
            costume_colour, costume_pattern = similarities(features["costume"], reference["costume"])
            face = 0.65 * face_colour + 0.35 * face_pattern
            costume = math.sqrt(costume_colour * costume_pattern)
            comparisons.append({"character": name, "face_similarity": round(face, 6), "costume_similarity": round(costume, 6),
                                "costume_colour_similarity": round(costume_colour, 6), "costume_pattern_similarity": round(costume_pattern, 6),
                                "character_score": round(0.7 * face + 0.3 * costume, 6)})
        comparisons.sort(key=lambda item: (-item["character_score"], item["character"]))
        best = comparisons[0]
        reasons = list(self.review_frames.get(frame.name, []))
        hard_review = bool(reasons)
        for key in ["face", "costume"]:
            if not features[key].usable:
                reasons.append(key + " region is blank or unusable")
                hard_review = True
            if best[key + "_similarity"] < threshold:
                reasons.append(key + " similarity below threshold")
        if len(comparisons) > 1 and best["character_score"] - comparisons[1]["character_score"] < 0.03:
            reasons.append("ambiguous best character")
            hard_review = True
        if self.expected_character is not None and best["character"] != self.expected_character:
            reasons.append("best character differs from expected character")
            hard_review = True
        return {"frame": frame.name, "best_character": best["character"], "face_similarity": best["face_similarity"],
                "costume_similarity": best["costume_similarity"], "score": min(best["face_similarity"], best["costume_similarity"]),
                "decision": "review" if reasons else "pass", "flagged": bool(reasons), "reason": "; ".join(reasons) if reasons else "both regions meet threshold",
                "threshold": threshold, "review_required": hard_review, "comparisons": comparisons}

def inspect_folder(matcher, frames, threshold=None):
    frames = Path(frames)
    if not frames.is_dir():
        raise QCError("frame folder is missing")
    paths = sorted(path for path in frames.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise QCError("frame folder contains no PNG/JPG images")
    rows = [matcher.compare(path, threshold) for path in paths]
    return sorted(rows, key=lambda row: (row["score"], row["frame"]))

def write_reports(rows, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (output / "report.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            safe = {key: row[key] for key in FIELDS}
            for key, value in safe.items():
                if isinstance(value, str) and value.startswith(("=", "+", "-", "@")):
                    safe[key] = "'" + value
            writer.writerow(safe)

def evaluate_threshold(rows, labels, threshold):
    threshold = threshold_value(threshold)
    if not isinstance(labels, list) or not labels:
        raise QCError("labels must be a nonempty list")
    if any(not isinstance(item, dict) or not isinstance(item.get("frame"), str) for item in labels):
        raise QCError("each label must contain a string frame filename")
    if len({item.get("frame") for item in labels if isinstance(item, dict)}) != len(labels):
        raise QCError("label filenames must be unique")
    indexed = {row["frame"]: row for row in rows}
    correct = false_pass = false_flag = positives = negatives = 0
    for item in labels:
        if not isinstance(item, dict) or item.get("label") not in {"match", "mismatch"} or item.get("frame") not in indexed:
            raise QCError("each label must name an inspected frame and be match or mismatch")
        row = indexed[item["frame"]]
        passed = row["score"] >= threshold and not row.get("review_required", False)
        match = item["label"] == "match"
        positives += match
        negatives += not match
        correct += passed == match
        false_pass += passed and not match
        false_flag += not passed and match
    return {"threshold": threshold, "accuracy": correct / len(labels), "correct": correct, "total": len(labels),
            "false_pass_count": false_pass, "false_flag_count": false_flag, "match_count": positives, "mismatch_count": negatives,
            "false_pass_rate": false_pass / negatives if negatives else None, "false_flag_rate": false_flag / positives if positives else None}

def calibrate(rows, labels, thresholds):
    if not thresholds:
        raise QCError("provide at least one threshold")
    results = [evaluate_threshold(rows, labels, value) for value in thresholds]
    best = max(results, key=lambda r: (r["accuracy"], -r["false_pass_count"], -r["false_flag_count"], -abs(r["threshold"] - DEFAULT_THRESHOLD)))
    return {"recommended_threshold": best["threshold"], "results": results,
            "selection_rule": "calibration accuracy; fewer false passes; fewer false flags; nearest default",
            "scope": "this labeled calibration set only; independently evaluate on held-out images"}

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for command in ["check", "calibrate"]:
        subparser = subcommands.add_parser(command)
        subparser.add_argument("--frames", type=Path, required=True)
        subparser.add_argument("--config", type=Path, required=True)
        subparser.add_argument("--output", type=Path, required=True)
        if command == "check":
            subparser.add_argument("--threshold", type=float)
        else:
            subparser.add_argument("--labels", type=Path, required=True)
            subparser.add_argument("--thresholds", type=float, nargs="+", default=[0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95])
    args = parser.parse_args(argv)
    try:
        if sys.version_info < (3, 11):
            raise QCError("Python 3.11 or newer is required")
        matcher = Matcher(args.config)
        rows = inspect_folder(matcher, args.frames, getattr(args, "threshold", None))
        if args.command == "calibrate":
            result = calibrate(rows, read_json(args.labels), args.thresholds)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"frames": len(rows), "recommended_threshold": result["recommended_threshold"]}))
        else:
            write_reports(rows, args.output)
            print(json.dumps({"frames": len(rows), "flagged": sum(row["flagged"] for row in rows), "output": str(args.output)}))
        return 0
    except QCError as error:
        print("QC error: " + str(error), file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
````

## File: development/verification-input-freeze.json
````json
{
  "frozen_at": "2026-12-16T07:39:47.463582+00:00",
  "seed": 76129,
  "original_files_unchanged": true,
  "files": [
    {
      "path": "examples\\verification\\frames\\frame_01.jpg",
      "sha256": "2743ce65b568cba12fdfd5199553801359470b5588295cd1e8feda479477a659"
    },
    {
      "path": "examples\\verification\\frames\\frame_02.png",
      "sha256": "69e7f5eb8248237fb408063d25c38c3f52de5ae41ddb127ad7e6d8a35f4067c2"
    },
    {
      "path": "examples\\verification\\frames\\frame_03.png",
      "sha256": "c76c6135cf8c25cca4876deba167d37dfa5950d8ab2c9189a047ab97c2407e0c"
    },
    {
      "path": "examples\\verification\\frames\\frame_04.png",
      "sha256": "406ab21ff101c8c37473353ec7d3e09aea8ad7808d6e34bca3bc4f44b760faed"
    },
    {
      "path": "examples\\verification\\frames\\frame_05.jpg",
      "sha256": "634731a21b539fcea7e068f3f7a231eac4b0a896e749edb65a79fa0a907fbb94"
    },
    {
      "path": "examples\\verification\\frames\\frame_06.png",
      "sha256": "8dadfa1899dc6670f0eff596d114039349a83822c7f969a2c6ae8e940a12922a"
    },
    {
      "path": "examples\\verification\\frames\\frame_07.png",
      "sha256": "5a28503260165aaa2821ff916ae0d70b0d5550a651e68ed4309c040360960120"
    },
    {
      "path": "examples\\verification\\frames\\frame_08.png",
      "sha256": "c3722822fdbd25632d446c2eae2948da7d2f761054b8956b46e920b9fb7fc26d"
    },
    {
      "path": "examples\\verification\\frames\\frame_09.jpg",
      "sha256": "be8e154116b1d94cd4dba16967650b591a2c630d7c64bb5be18fe4cf92f2aefa"
    },
    {
      "path": "examples\\verification\\frames\\frame_10.png",
      "sha256": "e044f7671ccfc108791afa3feac50f0c3a72d91e6e786200d663cdaf9049c761"
    },
    {
      "path": "examples\\verification\\frames\\frame_11.png",
      "sha256": "c59bb70bf796c00232a72be194874ca2a5503b41607e745aae6570077b7bbc47"
    },
    {
      "path": "examples\\verification\\frames\\frame_12.png",
      "sha256": "d50545697950100f54a0e78e9ad9f9f1dfbea3971442503d7475108f825d646b"
    },
    {
      "path": "examples\\verification\\frames\\frame_13.jpg",
      "sha256": "b765df2849cebfe19c453216046879d494d027ece39b570af6768a1a4319b378"
    },
    {
      "path": "examples\\verification\\frames\\frame_14.png",
      "sha256": "d8a2e598abf0188974dd4a06538c8d536c72192730ac7b383a8d07ed48562fd4"
    },
    {
      "path": "examples\\verification\\frames\\frame_15.png",
      "sha256": "0656d143ec7e310d7e7e9eea7c4dc293e547ec2bd9933c4e5601d0f1e967b641"
    },
    {
      "path": "examples\\verification\\frames\\frame_16.png",
      "sha256": "2840ff93f370f54cdd0da62c05bd954b9f5d7ebb5a05e8cdb0dc44aeb2f0e296"
    },
    {
      "path": "examples\\verification\\frames\\frame_17.jpg",
      "sha256": "8c254803167a48d10f98b5d12e21d609f7e4395f2d1f635365b8af967a8cc7c4"
    },
    {
      "path": "examples\\verification\\frames\\frame_18.png",
      "sha256": "6b7b634a9952e401c731e1c5c8a1fb5a0a5c39330b2929e3f8869d9dd4d743fd"
    },
    {
      "path": "examples\\verification\\frames\\frame_19.png",
      "sha256": "9acfc77f3e7f31885b80b38f5cc05ef86fae7b48f3cb336bb85224099ef781ae"
    },
    {
      "path": "examples\\verification\\frames\\frame_20.png",
      "sha256": "17e35dd1fa3f5913de4172aa644f327fe457eff6f2e2e7a4028e795825960aff"
    },
    {
      "path": "examples\\verification\\frames\\frame_21.jpg",
      "sha256": "8a081011bd251628fadd802a96f9e8554ffe8fc012a402bade0bfb585e0f9cd4"
    },
    {
      "path": "examples\\verification\\frames\\frame_22.png",
      "sha256": "fb19e94f96d318f16037071ef18b375d04659d9246f6d9842e3fb46b1d56c3ea"
    },
    {
      "path": "examples\\verification\\frames\\frame_23.png",
      "sha256": "d92fab835c9a795cac0412496acd627ef8c076c63e214f2c3d57482d20a8e45f"
    },
    {
      "path": "examples\\verification\\frames\\frame_24.png",
      "sha256": "1a6a28dbbbe443f186633cf64da9e421d338a7071bf547969d95e3067d947d63"
    },
    {
      "path": "examples\\verification\\frames\\frame_25.jpg",
      "sha256": "1b5d74f86e1d61b4dd2ad09ed715a3b2806a1a75a179a463b04c473bad4f0519"
    },
    {
      "path": "examples\\verification\\frames\\frame_26.png",
      "sha256": "4567cffeb37bcda926a81ee520cce7741cf32042f104f70494521a7c541c2e56"
    },
    {
      "path": "examples\\verification\\frames\\frame_27.png",
      "sha256": "d29cacd8b35302f9f4bb44b00f8a94d736258b575fc9d260ec106b2e5ff0704a"
    },
    {
      "path": "examples\\verification\\frames\\frame_28.png",
      "sha256": "1c83cb0b76938661287f57c06791c50c0a9f769265ab207c5adb0cadcaef29fb"
    },
    {
      "path": "examples\\verification\\frames\\frame_29.jpg",
      "sha256": "bc12cbb942ba4b19a3cfa016f2494037849042640f8e133c89b533e4a456793b"
    },
    {
      "path": "examples\\verification\\frames\\frame_30.png",
      "sha256": "237695b13c90ee8b87e3c9a838c93ee0d121ab05edce7cbe2f45dc74186ffa32"
    },
    {
      "path": "examples\\verification\\frames\\frame_31.png",
      "sha256": "aa10c895e089340fff690f17d71bb80adfd5bdd8b012f4224c829f889878cbd9"
    },
    {
      "path": "examples\\verification\\frames\\frame_32.png",
      "sha256": "24cb42f033774549b695d5da3c0ca5b502dbe09465113c18214d6610833825d6"
    },
    {
      "path": "examples\\verification\\labels.json",
      "sha256": "0fb05b1c5a1e98dc9ec0f8e793cffb653d2be898dda94ce95429543e7cbcd8e0"
    }
  ]
}
````
