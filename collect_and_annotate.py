"""Phase 1: Playwright collection + zero-shot OWL-ViT annotation to COCO JSON."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import OwlViTForObjectDetection, OwlViTProcessor

from src.coco_utils import empty_coco, save_coco, validate_coco
from src.scraper import RAW_DIR, TARGET_IMAGES, collect_images

ROOT = Path(__file__).resolve().parent
COCO_PATH = ROOT / "data" / "annotations" / "coco.json"

# Foundational open-vocabulary detector (Hugging Face OWL-ViT).
MODEL_ID = "google/owlvit-base-patch32"

CATEGORIES = [
    {"id": 1, "name": "robotic_arm", "supercategory": "robot"},
    {"id": 2, "name": "person", "supercategory": "human"},
    {"id": 3, "name": "industrial_machine", "supercategory": "equipment"},
]

TEXT_QUERIES = [
    "an industrial robotic arm",
    "a person",
    "an industrial machine",
]

QUERY_TO_CATEGORY = {0: 1, 1: 2, 2: 3}
SCORE_THRESHOLD = 0.12
INFER_MAX_SIDE = 512


def _resize_for_inference(image: Image.Image) -> tuple[Image.Image, float, float]:
    width, height = image.size
    scale = INFER_MAX_SIDE / max(width, height)
    if scale >= 1:
        return image, 1.0, 1.0
    infer_w = max(1, int(width * scale))
    infer_h = max(1, int(height * scale))
    return image.resize((infer_w, infer_h), Image.Resampling.BILINEAR), width / infer_w, height / infer_h


def annotate_images(image_dir: Path, coco_path: Path, device: str | None = None) -> Path:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = OwlViTProcessor.from_pretrained(MODEL_ID)
    model = OwlViTForObjectDetection.from_pretrained(MODEL_ID).to(device)
    model.eval()

    coco = empty_coco("Zero-shot OWL-ViT annotations for industrial robotic arms")
    coco["categories"] = CATEGORIES

    image_paths = sorted(image_dir.glob("*.jpg")) + sorted(image_dir.glob("*.png"))
    annotation_id = 1

    for image_id, image_path in enumerate(tqdm(image_paths, desc="Annotating"), start=1):
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        coco["images"].append(
            {
                "id": image_id,
                "file_name": image_path.name,
                "width": width,
                "height": height,
                "license": 1,
            }
        )

        infer_image, sx, sy = _resize_for_inference(image)
        inputs = processor(text=[TEXT_QUERIES], images=infer_image, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)

        infer_w, infer_h = infer_image.size
        target_sizes = torch.tensor([(infer_h, infer_w)], device=device)
        results = processor.post_process_object_detection(
            outputs=outputs,
            target_sizes=target_sizes,
            threshold=SCORE_THRESHOLD,
        )[0]

        boxes = results["boxes"].cpu()
        scores = results["scores"].cpu()
        labels = results["labels"].cpu()

        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = box.tolist()
            x1 = max(0.0, min(float(x1) * sx, width))
            y1 = max(0.0, min(float(y1) * sy, height))
            x2 = max(0.0, min(float(x2) * sx, width))
            y2 = max(0.0, min(float(y2) * sy, height))
            bbox_w = round(x2 - x1, 2)
            bbox_h = round(y2 - y1, 2)
            if bbox_w < 2 or bbox_h < 2:
                continue
            category_id = QUERY_TO_CATEGORY.get(int(label), 1)
            coco["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": [round(x1, 2), round(y1, 2), bbox_w, bbox_h],
                    "area": round(bbox_w * bbox_h, 2),
                    "iscrowd": 0,
                    "score": round(float(score), 4),
                }
            )
            annotation_id += 1

    errors = validate_coco(coco)
    if errors:
        raise ValueError("COCO schema validation failed:\n" + "\n".join(errors))
    save_coco(coco, coco_path)
    print(f"Saved {len(coco['images'])} images and {len(coco['annotations'])} boxes to {coco_path}")
    return coco_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scrape and zero-shot annotate images.")
    parser.add_argument("--target-images", type=int, default=TARGET_IMAGES)
    parser.add_argument("--skip-scrape", action="store_true")
    parser.add_argument("--skip-annotate", action="store_true")
    parser.add_argument("--no-playwright", action="store_true")
    parser.add_argument("--image-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--coco-path", type=Path, default=COCO_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.skip_scrape:
        collect_images(args.target_images, use_playwright=not args.no_playwright)
    if not args.skip_annotate:
        annotate_images(args.image_dir, args.coco_path)


if __name__ == "__main__":
    main()
