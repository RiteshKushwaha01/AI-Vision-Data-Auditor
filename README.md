# AI Vision Data Auditor

I built this as my submission for the **Augle AI Intern Assignment (AI / ML Engineering Track)**.

The brief asked for an end-to-end pipeline: scrape images, auto-label them, train a custom PyTorch model, then audit the dataset with a RAG system and tool calling. I chose **industrial robotic arms** as the object category because it matches the kind of factory vision work Augle does.

I wrote the collection, annotation, training, and auditor myself as one project so I could connect the pieces instead of treating them as four separate scripts.

---

## What I set out to build

Three phases, in order:

```text
Wikimedia Commons
        |
        v
I collect images          Playwright + Commons API  (>= 150 photos)
        |
        v
I auto-label them         OWL-ViT zero-shot boxes -> COCO JSON
        |
        v
I preprocess              OpenCV resize, normalize, affine (boxes follow the image)
        |
        v
I train                   Custom CNN in PyTorch (not a stock ResNet)
        |
        v
I audit                   RAG over COCO + training logs, with Python tools
```

---

## What I used and why

| Piece | I used | Why I picked it |
| --- | --- | --- |
| Language | Python 3.11 | What I already write in, and what the assignment expects |
| Browser automation | Playwright 1.51 | Required for systematic scraping |
| Image source | Wikimedia Commons | High-res photos I can actually reuse, plus a public API |
| Downloads / API | requests | Commons search and file fetch |
| Zero-shot detector | OWL-ViT (`google/owlvit-base-patch32`) via Transformers 4.51 | Open-source foundation model in the same family as Grounding DINO / SAM |
| Geometry | OpenCV 4.11 + Pillow | Resize, affine, and warp boxes with the same matrix |
| Training | PyTorch 2.6 | Custom CNN and a loop I wrote myself |
| Tracking | TensorBoard 2.19 | Loss curves and a sample image each epoch |
| Auditor retrieval | TF-IDF + cosine (NumPy) | Works offline; I did not need a separate vector database |
| Optional write-up | OpenAI API | Only if I set `OPENAI_API_KEY`; otherwise I still run tools locally |
| Progress | tqdm | Long scrape / annotate runs |

I **did not** use `torchvision.models.resnet*` or Hugging Face `Trainer`. The assignment asked for a custom backbone and a manual training loop, so I stuck to that.

---

## Phase 1 — How I collect and label images

### Collection

`collect_and_annotate.py` calls `src/scraper.py`.

I start Playwright on Wikimedia MediaSearch so the scrape still uses a real browser. If Chromium is missing or hangs, I fall back to the Commons API so I can still finish the 150-image target.

The scraper:

- Searches queries like KUKA, ABB, FANUC, cobot, Industrieroboter
- Keeps titles that look like industrial robots and drops obvious false hits (helicopters, wildlife)
- Prefers 1280px thumbs when Commons rate-limits original files
- Skips images smaller than 600×400
- Resumes if I run it again
- Writes `data/raw/robot_arm_XXXX.jpg` and `data/image_sources.csv`

### Auto-labeling

I did not hand-label 150 images. I ran **OWL-ViT** with three prompts:

- an industrial robotic arm
- a person
- an industrial machine

I map those to COCO categories `robotic_arm`, `person`, and `industrial_machine`. Inference is on a max side of 512 px, then I scale boxes back to the original image.

### COCO JSON

`src/coco_utils.py` writes and checks:

- image id, file name, width, height
- category id and name
- bbox `[x, y, width, height]`
- `area = width * height`
- `iscrowd`

I do **not** store polygon segmentation. I keep rectangular boxes (and the dataset can build box-shaped masks for the affine step). Validation fails if ids are missing or area does not match `w * h`.

Output: `data/annotations/coco.json`

```powershell
python collect_and_annotate.py
python collect_and_annotate.py --skip-scrape      # I already have images
python collect_and_annotate.py --skip-annotate    # scrape only
python collect_and_annotate.py --no-playwright    # API only
```

---

## Phase 2 — How I train

### Dataset (`dataset.py`)

`CocoDetectionDataset` reads COCO and the JPEGs. For each sample I:

1. Letterbox to 256×256
2. On train, add a small rotation / scale / shift
3. Warp the image with `cv2.warpAffine`
4. Push the **four corners** of each box through the same matrix, then take a new axis-aligned box and clip it
5. Warp masks the same way (`INTER_NEAREST`)
6. Normalize with ImageNet mean and std

If the box and the image did not share one matrix, the labels would be wrong after augmentation. That is the part I spent time getting right.

### Model (`train.py`)

I named the network **SkipGridDetector**. It is a small detector I wrote from scratch:

- 7×7 stem so the first layer sees a bit more of a cluttered factory scene
- four residual stages I coded myself (skip is identity or 1×1)
- adaptive pool to an **8×8** grid
- one box per cell: objectness + `(cx, cy, w, h)` + class logits

### Loop

I wrote the loop by hand:

- BCE on objectness
- Smooth L1 on boxes (positive cells only)
- cross-entropy on classes
- AdamW, cosine LR, grad clip 5.0
- 85% / 15% split
- early stopping on val loss (patience 4)
- save `outputs/checkpoints/best.pt`
- log to TensorBoard and `outputs/training_metrics.json`

```powershell
python train.py --epochs 12 --batch-size 8
tensorboard --logdir outputs/tensorboard
```

---

## Phase 3 — How I audit the data

`llm_auditor.py` is how I ask questions about the dataset without opening JSON by hand.

1. I chunk the COCO file (per image) and the training metrics.
2. I retrieve with TF-IDF + cosine so the answer is grounded in those chunks.
3. I call **Python tools**, not just a prompt:

| Tool | What I use it for |
| --- | --- |
| `find_small_bounding_boxes` | Boxes whose area is ≤ 0.5% of the image (likely noise) |
| `compute_class_imbalance` | Counts and max/min ratio |
| `compute_bbox_area_statistics` | Min / mean / max / percentiles |
| `summarize_training_metrics` | Best epoch and train/val loss |

If I export `OPENAI_API_KEY`, the write-up comes from the LLM using those tool results. If not, I still print a grounded local summary. The assignment cares that tools actually run; both paths do that.

```powershell
python llm_auditor.py --demo
python llm_auditor.py --query "Which class is underrepresented?"
```

`--demo` always fires two different tool paths: small boxes, then imbalance + training. I save the transcript at `outputs/auditor_demo.json`.

---

## Project layout

```text
ai-vision-data-auditor/
├── collect_and_annotate.py
├── dataset.py
├── train.py
├── llm_auditor.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── scraper.py
│   └── coco_utils.py
├── tests/
│   └── test_geometry.py
├── data/
│   ├── raw/                      # JPEGs (not committed)
│   ├── image_sources.csv
│   └── annotations/coco.json
└── outputs/
    ├── checkpoints/best.pt
    ├── training_metrics.json
    ├── auditor_demo.json
    └── tensorboard/
```

---

## How I set this up on a local machine

I need Python **3.10 or 3.11**, about **5 GB** free (venv + first OWL-ViT download), and internet for scrape / pip / the model. GPU is optional. I trained on **CPU**.

### Windows (PowerShell)

```powershell
git clone https://github.com/RiteshKushwaha01/AI-Vision-Data-Auditor
cd ai-vision-data-auditor

python -m venv venv
.\venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m playwright install chromium
```

If `torch` fails:

```powershell
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### macOS / Linux

```bash
git clone https://github.com/RiteshKushwaha01/AI-Vision-Data-Auditor
cd ai-vision-data-auditor
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium
```

Optional:

```powershell
$env:OPENAI_API_KEY="sk-..."
```

---

## How I run it

From the project root, venv on:

```powershell
python collect_and_annotate.py
python train.py --epochs 12 --batch-size 8
python llm_auditor.py --demo
python tests/test_geometry.py
```

If `data/raw/` already has the 150 images, I skip scrape:

```powershell
python collect_and_annotate.py --skip-scrape
```

The first annotate downloads OWL-ViT into `~/.cache/huggingface`. After that it reuses the cache.

---

## Results from my run

| What I measured | Number |
| --- | --- |
| Images collected | 150 |
| COCO boxes | 390 |
| robotic_arm | 91 |
| person | 221 |
| industrial_machine | 78 |
| Epochs | 12 |
| Batch size | 8 |
| Device | CPU |
| Best epoch | 9 |
| Best val loss | 1.116 |
| Final train / val | 0.964 / 1.155 |
| Tiny boxes (≤ 0.5% of image) | 40 |
| Class max/min | 2.83 |

Person boxes dominate because OWL-ViT often fires on people standing next to the arm. That is exactly the kind of imbalance I wanted the auditor to surface.

---

## What I would do next

If I had more time I would:

- Tighten OWL-ViT prompts so fewer “person” boxes leak in
- Add SAM masks on top of the boxes
- Try a slightly deeper custom head (still not a stock ResNet)
- Plug a local LLM into the same tools
- Put class counts and loss curves on a small dashboard

---

## Submission

This is my individual implementation of the assignment. I keep the GitHub repo private and share access for review. I include `coco.json`, `training_metrics.json`, and `auditor_demo.json` so the labels, curves, and tool traces can be checked without a full retrain. Raw JPEGs stay out of git (`data/raw/` is gitignored); they come back with `collect_and_annotate.py`.
