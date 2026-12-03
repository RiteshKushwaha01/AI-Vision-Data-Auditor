"""Phase 3: RAG auditor over COCO JSON + training metrics, with tool calling."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parent
COCO_PATH = ROOT / "data" / "annotations" / "coco.json"
METRICS_PATH = ROOT / "outputs" / "training_metrics.json"


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


class TfidfStore:
    """Minimal in-memory vector store (TF-IDF + cosine)."""

    def __init__(self, chunks: list[dict[str, str]]) -> None:
        self.chunks = chunks
        docs = [tokenize(chunk["text"]) for chunk in chunks]
        df: dict[str, int] = {}
        for tokens in docs:
            for term in set(tokens):
                df[term] = df.get(term, 0) + 1
        self.vocab = {term: index for index, term in enumerate(sorted(df))}
        n_docs = max(len(docs), 1)
        self.idf = np.zeros(len(self.vocab), dtype=np.float32)
        for term, index in self.vocab.items():
            self.idf[index] = math.log((n_docs + 1) / (df[term] + 1)) + 1.0
        self.matrix = np.zeros((len(docs), len(self.vocab)), dtype=np.float32)
        for row, tokens in enumerate(docs):
            if not tokens or not self.vocab:
                continue
            counts: dict[str, int] = {}
            for term in tokens:
                counts[term] = counts.get(term, 0) + 1
            for term, count in counts.items():
                if term in self.vocab:
                    tf = count / len(tokens)
                    self.matrix[row, self.vocab[term]] = tf * self.idf[self.vocab[term]]
            norm = np.linalg.norm(self.matrix[row])
            if norm > 0:
                self.matrix[row] /= norm

    def _embed(self, text: str) -> np.ndarray:
        tokens = tokenize(text)
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        if not tokens or not self.vocab:
            return vec
        counts: dict[str, int] = {}
        for term in tokens:
            counts[term] = counts.get(term, 0) + 1
        for term, count in counts.items():
            if term in self.vocab:
                vec[self.vocab[term]] = (count / len(tokens)) * self.idf[self.vocab[term]]
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def search(self, query: str, k: int = 4) -> list[dict[str, Any]]:
        if self.matrix.size == 0:
            return []
        q = self._embed(query)
        scores = self.matrix @ q
        order = np.argsort(-scores)[:k]
        hits = []
        for index in order:
            hits.append(
                {
                    "id": self.chunks[index]["id"],
                    "text": self.chunks[index]["text"],
                    "score": float(scores[index]),
                }
            )
        return hits


def chunk_coco(coco: dict[str, Any]) -> list[dict[str, str]]:
    chunks: list[dict[str, str]] = []
    cat_map = {c["id"]: c["name"] for c in coco.get("categories", [])}
    counts: dict[str, int] = {name: 0 for name in cat_map.values()}
    areas: list[float] = []
    for annotation in coco.get("annotations", []):
        name = cat_map.get(annotation["category_id"], "unknown")
        counts[name] = counts.get(name, 0) + 1
        areas.append(float(annotation.get("area", 0)))

    summary = (
        f"Dataset summary: {len(coco.get('images', []))} images, "
        f"{len(coco.get('annotations', []))} annotations. "
        f"Class counts: {counts}. "
        f"Mean bounding box area: {np.mean(areas) if areas else 0:.1f}."
    )
    chunks.append({"id": "coco_summary", "text": summary})

    by_image: dict[int, list[dict[str, Any]]] = {}
    for annotation in coco.get("annotations", []):
        by_image.setdefault(annotation["image_id"], []).append(annotation)

    for image in coco.get("images", []):
        anns = by_image.get(image["id"], [])
        parts = []
        image_area = float(image["width"] * image["height"])
        for annotation in anns:
            name = cat_map.get(annotation["category_id"], "unknown")
            x, y, w, h = annotation["bbox"]
            ratio = float(annotation["area"]) / max(image_area, 1.0)
            flag = " suspiciously small bounding box label noise" if ratio <= 0.005 else ""
            parts.append(
                f"{name} bbox=[{x:.1f},{y:.1f},{w:.1f},{h:.1f}] "
                f"area={annotation['area']:.1f} area_ratio={ratio:.4f}{flag}"
            )
        body = "; ".join(parts) if parts else "no objects detected"
        chunks.append(
            {
                "id": f"image_{image['id']}",
                "text": (
                    f"Image {image['file_name']} id={image['id']} "
                    f"size={image['width']}x{image['height']}: {body}"
                ),
            }
        )
    return chunks


def chunk_metrics(metrics: dict[str, Any]) -> list[dict[str, str]]:
    history = metrics.get("history", [])
    lines = [
        f"Training ran on {metrics.get('device')} with grid {metrics.get('grid_size')} "
        f"and image size {metrics.get('image_size')}. Best val loss={metrics.get('best_val_loss')}."
    ]
    for row in history:
        lines.append(
            f"Epoch {row['epoch']}: train_loss={row['train_loss']:.4f} "
            f"val_loss={row['val_loss']:.4f} lr={row['lr']:.6f} "
            f"obj={row['train_obj_loss']:.4f} box={row['train_box_loss']:.4f} "
            f"cls={row['train_cls_loss']:.4f}"
        )
    return [{"id": "training_metrics", "text": " ".join(lines)}]


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., dict[str, Any]]


class DatasetTools:
    def __init__(self, coco: dict[str, Any], metrics: dict[str, Any] | None) -> None:
        self.coco = coco
        self.metrics = metrics or {}
        self.cat_map = {c["id"]: c["name"] for c in coco.get("categories", [])}

    def compute_bbox_area_statistics(self) -> dict[str, Any]:
        areas = [float(a.get("area", 0)) for a in self.coco.get("annotations", [])]
        if not areas:
            return {"count": 0, "message": "No annotations available."}
        arr = np.array(areas, dtype=np.float64)
        return {
            "count": int(arr.size),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "p05": float(np.percentile(arr, 5)),
            "p95": float(np.percentile(arr, 95)),
        }

    def find_small_bounding_boxes(self, area_ratio: float = 0.005, top_k: int = 8) -> dict[str, Any]:
        images = {img["id"]: img for img in self.coco.get("images", [])}
        suspects = []
        for annotation in self.coco.get("annotations", []):
            image = images.get(annotation["image_id"])
            if not image:
                continue
            image_area = float(image["width"] * image["height"])
            ratio = float(annotation["area"]) / max(image_area, 1.0)
            if ratio <= area_ratio:
                suspects.append(
                    {
                        "annotation_id": annotation["id"],
                        "file_name": image["file_name"],
                        "category": self.cat_map.get(annotation["category_id"], "unknown"),
                        "bbox": annotation["bbox"],
                        "area": annotation["area"],
                        "area_ratio": round(ratio, 6),
                    }
                )
        suspects.sort(key=lambda item: item["area_ratio"])
        return {
            "threshold_area_ratio": area_ratio,
            "suspect_count": len(suspects),
            "examples": suspects[:top_k],
        }

    def compute_class_imbalance(self) -> dict[str, Any]:
        counts: dict[str, int] = {name: 0 for name in self.cat_map.values()}
        for annotation in self.coco.get("annotations", []):
            name = self.cat_map.get(annotation["category_id"], "unknown")
            counts[name] = counts.get(name, 0) + 1
        total = sum(counts.values())
        ratios = {
            name: round(count / total, 4) if total else 0.0
            for name, count in counts.items()
        }
        imbalance_ratio = (
            (max(counts.values()) / max(min(v for v in counts.values() if v > 0), 1))
            if total
            else 0.0
        )
        return {
            "counts": counts,
            "ratios": ratios,
            "total": total,
            "max_over_min": round(float(imbalance_ratio), 3),
            "warning": imbalance_ratio >= 3.0,
        }

    def summarize_training_metrics(self) -> dict[str, Any]:
        history = self.metrics.get("history", [])
        if not history:
            return {"message": "training_metrics.json not found or empty."}
        best = min(history, key=lambda row: row["val_loss"])
        last = history[-1]
        return {
            "epochs_logged": len(history),
            "best_epoch": best["epoch"],
            "best_val_loss": best["val_loss"],
            "final_train_loss": last["train_loss"],
            "final_val_loss": last["val_loss"],
            "device": self.metrics.get("device"),
        }


def build_tools(dataset_tools: DatasetTools) -> dict[str, Tool]:
    return {
        "find_small_bounding_boxes": Tool(
            name="find_small_bounding_boxes",
            description="Find boxes whose area is a tiny fraction of the image.",
            fn=dataset_tools.find_small_bounding_boxes,
        ),
        "compute_class_imbalance": Tool(
            name="compute_class_imbalance",
            description="Count classes and report imbalance ratios.",
            fn=dataset_tools.compute_class_imbalance,
        ),
        "compute_bbox_area_statistics": Tool(
            name="compute_bbox_area_statistics",
            description="Compute min/mean/max bounding-box areas.",
            fn=dataset_tools.compute_bbox_area_statistics,
        ),
        "summarize_training_metrics": Tool(
            name="summarize_training_metrics",
            description="Summarize train/val loss from the metrics log.",
            fn=dataset_tools.summarize_training_metrics,
        ),
    }


def plan_tools(question: str) -> list[str]:
    q = question.lower()
    names: list[str] = []
    if any(word in q for word in ("small", "tiny", "suspicious", "area ratio")):
        names.append("find_small_bounding_boxes")
    if any(word in q for word in ("imbalance", "class", "category", "distribution")):
        names.append("compute_class_imbalance")
    if any(word in q for word in ("area", "bbox", "box size", "statistics")):
        names.append("compute_bbox_area_statistics")
    if any(word in q for word in ("train", "loss", "epoch", "metric", "overfit")):
        names.append("summarize_training_metrics")
    if not names:
        names = ["compute_bbox_area_statistics", "compute_class_imbalance"]
    # Preserve order, drop duplicates.
    seen: set[str] = set()
    ordered = []
    for name in names:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def synthesize(
    question: str,
    retrieved: list[dict[str, Any]],
    tool_trace: list[dict[str, Any]],
) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    context = "\n".join(f"- {hit['text'][:400]}" for hit in retrieved)
    tool_blob = json.dumps(tool_trace, indent=2)[:4000]
    if api_key:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            completion = client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You audit computer-vision datasets. Ground every claim "
                            "in the retrieved chunks and tool outputs. Be concise."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Question: {question}\n\nRetrieved context:\n{context}"
                            f"\n\nTool outputs:\n{tool_blob}"
                        ),
                    },
                ],
                temperature=0.1,
            )
            return completion.choices[0].message.content or ""
        except Exception as error:
            print(f"OpenAI call failed, using local synthesizer: {error}")

    lines = [f"Question: {question}", "Grounded findings:"]
    for call in tool_trace:
        lines.append(f"Tool `{call['tool']}` returned {json.dumps(call['result'])[:800]}")
    if retrieved:
        lines.append("Retrieved context:")
        for hit in retrieved[:3]:
            lines.append(f"- ({hit['score']:.3f}) {hit['text'][:240]}")
    return "\n".join(lines)


def answer_question(
    question: str,
    store: TfidfStore,
    tools: dict[str, Tool],
) -> dict[str, Any]:
    retrieved = store.search(question, k=5)
    selected = plan_tools(question)
    tool_trace = []
    for name in selected:
        result = tools[name].fn()
        tool_trace.append({"tool": name, "result": result})
    text = synthesize(question, retrieved, tool_trace)
    return {
        "question": question,
        "tools_called": selected,
        "tool_trace": tool_trace,
        "retrieved": retrieved,
        "answer": text,
    }


def run_demo(store: TfidfStore, tools: dict[str, Tool]) -> list[dict[str, Any]]:
    queries = [
        "Are there suspiciously small bounding boxes that might be labeling noise?",
        "Is there class imbalance, and how did training loss evolve?",
    ]
    reports = []
    for query in queries:
        print("\n" + "=" * 72)
        print(f"DEMO QUERY: {query}")
        report = answer_question(query, store, tools)
        print(f"TOOLS CALLED: {report['tools_called']}")
        print(report["answer"])
        reports.append(report)
    demo_path = ROOT / "outputs" / "auditor_demo.json"
    demo_path.parent.mkdir(parents=True, exist_ok=True)
    demo_path.write_text(json.dumps(reports, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote demo transcript to {demo_path}")
    return reports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RAG + tool-calling dataset auditor.")
    parser.add_argument("--query", type=str, default=None)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--coco", type=Path, default=COCO_PATH)
    parser.add_argument("--metrics", type=Path, default=METRICS_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    coco = load_json(args.coco)
    metrics = load_json(args.metrics) if args.metrics.exists() else {}
    chunks = chunk_coco(coco) + chunk_metrics(metrics)
    store = TfidfStore(chunks)
    dataset_tools = DatasetTools(coco, metrics)
    tools = build_tools(dataset_tools)

    if args.query:
        report = answer_question(args.query, store, tools)
        print(json.dumps({"tools_called": report["tools_called"]}, indent=2))
        print(report["answer"])
        return
    run_demo(store, tools)


if __name__ == "__main__":
    main()
