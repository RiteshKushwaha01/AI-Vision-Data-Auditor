"""Custom PyTorch Dataset with OpenCV resize, normalize, and affine geometry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent
DEFAULT_COCO = ROOT / "data" / "annotations" / "coco.json"
DEFAULT_IMAGE_DIR = ROOT / "data" / "raw"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def xywh_to_corners(bbox: np.ndarray) -> np.ndarray:
    """Convert COCO [x, y, w, h] to four corner points."""
    x, y, width, height = bbox
    return np.array(
        [
            [x, y],
            [x + width, y],
            [x + width, y + height],
            [x, y + height],
        ],
        dtype=np.float32,
    )


def transform_bboxes(
    bboxes: np.ndarray,
    matrix: np.ndarray,
    out_width: int,
    out_height: int,
    min_size: float = 2.0,
) -> np.ndarray:
    """Apply a 2x3 affine matrix to COCO xywh boxes via corner warping."""
    if bboxes.size == 0:
        return bboxes.reshape(0, 4)

    warped: list[list[float]] = []
    for bbox in bboxes:
        corners = xywh_to_corners(bbox)
        ones = np.ones((4, 1), dtype=np.float32)
        homogeneous = np.hstack([corners, ones])
        projected = (matrix @ homogeneous.T).T
        x_min = float(np.clip(projected[:, 0].min(), 0, out_width - 1))
        x_max = float(np.clip(projected[:, 0].max(), 0, out_width - 1))
        y_min = float(np.clip(projected[:, 1].min(), 0, out_height - 1))
        y_max = float(np.clip(projected[:, 1].max(), 0, out_height - 1))
        width = x_max - x_min
        height = y_max - y_min
        if width < min_size or height < min_size:
            continue
        warped.append([x_min, y_min, width, height])
    if not warped:
        return np.zeros((0, 4), dtype=np.float32)
    return np.array(warped, dtype=np.float32)


def transform_masks(
    masks: np.ndarray,
    matrix: np.ndarray,
    out_width: int,
    out_height: int,
) -> np.ndarray:
    """Warp binary masks with the same affine matrix as the image."""
    if masks.size == 0:
        return masks.reshape(0, out_height, out_width)
    warped = [
        cv2.warpAffine(
            mask.astype(np.uint8),
            matrix,
            (out_width, out_height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        for mask in masks
    ]
    return np.stack(warped, axis=0)


def boxes_to_masks(bboxes: np.ndarray, height: int, width: int) -> np.ndarray:
    """Create rectangular pseudo-masks so mask geometry stays in the pipeline."""
    if bboxes.size == 0:
        return np.zeros((0, height, width), dtype=np.uint8)
    masks = np.zeros((len(bboxes), height, width), dtype=np.uint8)
    for index, (x, y, box_w, box_h) in enumerate(bboxes):
        x1 = int(np.floor(x))
        y1 = int(np.floor(y))
        x2 = int(np.ceil(x + box_w))
        y2 = int(np.ceil(y + box_h))
        masks[index, y1:y2, x1:x2] = 1
    return masks


def build_affine_matrix(
    src_width: int,
    src_height: int,
    out_size: int,
    rng: np.random.Generator,
    training: bool,
) -> np.ndarray:
    """Resize to a square, then optionally apply rotation / scale / translation."""
    scale = out_size / max(src_width, src_height)
    resized_w = src_width * scale
    resized_h = src_height * scale
    tx = (out_size - resized_w) / 2.0
    ty = (out_size - resized_h) / 2.0
    matrix = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)

    if not training:
        return matrix

    angle = float(rng.uniform(-12.0, 12.0))
    extra_scale = float(rng.uniform(0.9, 1.1))
    shift_x = float(rng.uniform(-0.04, 0.04) * out_size)
    shift_y = float(rng.uniform(-0.04, 0.04) * out_size)
    center = (out_size / 2.0, out_size / 2.0)
    aug = cv2.getRotationMatrix2D(center, angle, extra_scale)
    aug[0, 2] += shift_x
    aug[1, 2] += shift_y

    # Compose 3x3 then drop back to 2x3 for cv2.warpAffine.
    m3 = np.vstack([matrix, [0.0, 0.0, 1.0]])
    a3 = np.vstack([aug, [0.0, 0.0, 1.0]])
    composed = a3 @ m3
    return composed[:2]


def normalize_image(image_rgb: np.ndarray) -> np.ndarray:
    image = image_rgb.astype(np.float32) / 255.0
    return (image - IMAGENET_MEAN) / IMAGENET_STD


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert CHW float tensor back to uint8 HWC RGB for TensorBoard."""
    array = tensor.detach().cpu().permute(1, 2, 0).numpy()
    array = array * IMAGENET_STD + IMAGENET_MEAN
    array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
    return array


class CocoDetectionDataset(Dataset):
    """Reads COCO JSON and yields tensors with geometry-correct labels."""

    def __init__(
        self,
        coco_path: Path = DEFAULT_COCO,
        image_dir: Path = DEFAULT_IMAGE_DIR,
        image_size: int = 256,
        training: bool = True,
        seed: int = 42,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.image_size = image_size
        self.training = training
        self.rng = np.random.default_rng(seed)

        payload = json.loads(Path(coco_path).read_text(encoding="utf-8"))
        self.categories = {cat["id"]: cat["name"] for cat in payload["categories"]}
        self.num_classes = len(self.categories)
        self.category_to_index = {
            cat_id: index for index, cat_id in enumerate(sorted(self.categories))
        }

        annotations_by_image: dict[int, list[dict[str, Any]]] = {
            image["id"]: [] for image in payload["images"]
        }
        for annotation in payload["annotations"]:
            annotations_by_image[annotation["image_id"]].append(annotation)
        self.samples = [
            {
                "image": image,
                "annotations": annotations_by_image.get(image["id"], []),
            }
            for image in payload["images"]
            if (self.image_dir / image["file_name"]).exists()
        ]
        if not self.samples:
            raise FileNotFoundError(f"No COCO images found under {self.image_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        image_meta = sample["image"]
        path = self.image_dir / image_meta["file_name"]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        src_h, src_w = rgb.shape[:2]

        bboxes = np.array(
            [ann["bbox"] for ann in sample["annotations"]],
            dtype=np.float32,
        ).reshape(-1, 4)
        labels = np.array(
            [
                self.category_to_index[ann["category_id"]]
                for ann in sample["annotations"]
            ],
            dtype=np.int64,
        )
        masks = boxes_to_masks(bboxes, src_h, src_w)

        matrix = build_affine_matrix(src_w, src_h, self.image_size, self.rng, self.training)
        warped = cv2.warpAffine(
            rgb,
            matrix,
            (self.image_size, self.image_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        bboxes = transform_bboxes(bboxes, matrix, self.image_size, self.image_size)
        masks = transform_masks(masks, matrix, self.image_size, self.image_size)
        labels = labels[: len(bboxes)]

        image_tensor = torch.from_numpy(normalize_image(warped)).permute(2, 0, 1)
        boxes_xyxy = torch.zeros((len(bboxes), 4), dtype=torch.float32)
        for i, (x, y, width, height) in enumerate(bboxes):
            boxes_xyxy[i] = torch.tensor(
                [x, y, x + width, y + height], dtype=torch.float32
            )

        return {
            "image": image_tensor,
            "boxes": boxes_xyxy,
            "labels": torch.from_numpy(labels.astype(np.int64)),
            "masks": torch.from_numpy(masks.astype(np.uint8)),
            "file_name": image_meta["file_name"],
            "image_id": image_meta["id"],
        }


def detection_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "images": torch.stack([item["image"] for item in batch], dim=0),
        "boxes": [item["boxes"] for item in batch],
        "labels": [item["labels"] for item in batch],
        "file_names": [item["file_name"] for item in batch],
        "image_ids": [item["image_id"] for item in batch],
    }
