"""Sanity checks for affine box warping (assignment data-geometry criterion)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset import transform_bboxes, xywh_to_corners


def test_identity_affine_keeps_boxes() -> None:
    boxes = np.array([[10.0, 20.0, 30.0, 40.0]], dtype=np.float32)
    matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    out = transform_bboxes(boxes, matrix, out_width=200, out_height=200)
    assert np.allclose(out, boxes, atol=1e-4)


def test_translation_shifts_boxes() -> None:
    boxes = np.array([[10.0, 20.0, 30.0, 40.0]], dtype=np.float32)
    matrix = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -3.0]], dtype=np.float32)
    out = transform_bboxes(boxes, matrix, out_width=200, out_height=200)
    assert np.allclose(out[0], np.array([15.0, 17.0, 30.0, 40.0], dtype=np.float32), atol=1e-3)


def test_corners_match_xywh() -> None:
    corners = xywh_to_corners(np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32))
    assert corners.shape == (4, 2)
    assert np.allclose(corners[2], np.array([8.0, 12.0], dtype=np.float32))


if __name__ == "__main__":
    test_identity_affine_keeps_boxes()
    test_translation_shifts_boxes()
    test_corners_match_xywh()
    print("geometry tests passed")
