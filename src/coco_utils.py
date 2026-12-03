"""COCO JSON helpers and schema validation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REQUIRED_IMAGE_KEYS = {"id", "file_name", "width", "height"}
REQUIRED_ANN_KEYS = {"id", "image_id", "category_id", "bbox", "area", "iscrowd"}
REQUIRED_CAT_KEYS = {"id", "name"}


def empty_coco(description: str = "Industrial robotic arm dataset") -> dict[str, Any]:
    return {
        "info": {
            "description": description,
            "version": "1.0",
            "year": datetime.now(timezone.utc).year,
            "date_created": datetime.now(timezone.utc).isoformat(),
        },
        "licenses": [{"id": 1, "name": "Source-dependent Wikimedia license", "url": ""}],
        "images": [],
        "annotations": [],
        "categories": [],
    }


def validate_coco(coco: dict[str, Any]) -> list[str]:
    """Return a list of schema errors. Empty list means valid."""
    errors: list[str] = []
    for key in ("info", "images", "annotations", "categories"):
        if key not in coco:
            errors.append(f"Missing top-level key: {key}")
    if errors:
        return errors

    image_ids = set()
    for image in coco["images"]:
        missing = REQUIRED_IMAGE_KEYS - set(image)
        if missing:
            errors.append(f"Image {image.get('id')} missing {missing}")
        image_ids.add(image.get("id"))

    cat_ids = set()
    for category in coco["categories"]:
        missing = REQUIRED_CAT_KEYS - set(category)
        if missing:
            errors.append(f"Category {category.get('id')} missing {missing}")
        cat_ids.add(category.get("id"))

    for annotation in coco["annotations"]:
        missing = REQUIRED_ANN_KEYS - set(annotation)
        if missing:
            errors.append(f"Annotation {annotation.get('id')} missing {missing}")
            continue
        bbox = annotation["bbox"]
        if not (isinstance(bbox, list) and len(bbox) == 4):
            errors.append(f"Annotation {annotation['id']} bbox must be [x,y,w,h]")
            continue
        x, y, width, height = bbox
        if width < 0 or height < 0:
            errors.append(f"Annotation {annotation['id']} has negative bbox size")
        expected_area = round(float(width) * float(height), 2)
        if abs(float(annotation["area"]) - expected_area) > 2.0:
            errors.append(
                f"Annotation {annotation['id']} area {annotation['area']} "
                f"!= w*h {expected_area}"
            )
        if annotation["image_id"] not in image_ids:
            errors.append(f"Annotation {annotation['id']} has unknown image_id")
        if annotation["category_id"] not in cat_ids:
            errors.append(f"Annotation {annotation['id']} has unknown category_id")
    return errors


def save_coco(coco: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(coco, indent=2), encoding="utf-8")


def load_coco(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
