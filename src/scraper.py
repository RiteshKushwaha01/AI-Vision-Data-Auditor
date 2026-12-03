"""Playwright + Wikimedia Commons image collection."""

from __future__ import annotations

import csv
import io
import re
import time
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

import requests
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH = ROOT / "data" / "image_sources.csv"

TARGET_IMAGES = 150
MIN_WIDTH = 600
MIN_HEIGHT = 400
MAX_BYTES = 12 * 1024 * 1024

SEARCH_TERMS = [
    "KUKA industrial robot",
    "ABB IRB robot",
    "FANUC robot arm",
    "Yaskawa Motoman",
    "Universal Robots cobot",
    "industrial robotic arm",
    "Industrieroboter",
    "Schweissroboter",
    "robot industriel bras",
    "robot manipulator factory",
    "six axis industrial robot",
    "collaborative robot arm",
    "welding robot cell",
    "Staubli industrial robot",
    "Comau robot arm",
]

KEEP_PATTERN = re.compile(
    r"robot|kuka|fanuc|yaskawa|motoman|cobot|manipulator|irb|"
    r"universal robots|staubli|comau|nachi|industrieroboter|"
    r"schweiss|schwei[sß]robot|welding cell|robotique",
    re.IGNORECASE,
)

REJECT_PATTERN = re.compile(
    r"helicopter|aircraft|airplane|leopard|puma no\.|aero-service|"
    r"feline|wildlife|\bcat\b|\bdog\b|soccer|football|cartoon",
    re.IGNORECASE,
)

HEADERS = {
    "User-Agent": "AIVisionDatasetProject/1.0 (educational research; contact=intern-assignment)"
}


def log(message: str) -> None:
    print(message, flush=True)


def _next_index() -> int:
    existing = sorted(RAW_DIR.glob("robot_arm_*.jpg"))
    if not existing:
        return 1
    last = existing[-1].stem.split("_")[-1]
    return int(last) + 1


def _is_relevant(title: str, description: str) -> bool:
    blob = f"{title} {description}"
    if REJECT_PATTERN.search(blob):
        return False
    return bool(KEEP_PATTERN.search(blob))


def playwright_file_pages(query: str) -> list[str]:
    """Collect Commons file pages via Playwright. Fails fast if the browser hangs."""
    from playwright.sync_api import sync_playwright

    search_url = (
        "https://commons.wikimedia.org/w/index.php"
        f"?search={quote(query)}"
        "&title=Special:MediaSearch&type=image"
    )
    links: set[str] = set()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, timeout=20000)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.set_default_timeout(20000)
            page.goto(search_url, wait_until="domcontentloaded", timeout=20000)
            page.wait_for_timeout(1200)
            for _ in range(4):
                current = page.locator('a[href*="/wiki/File:"]').evaluate_all(
                    "(elements) => elements.map(el => el.href)"
                )
                links.update(current)
                page.mouse.wheel(0, 2200)
                page.wait_for_timeout(600)
        finally:
            browser.close()
    return list(links)


def api_search_candidates(session: requests.Session, query: str, limit: int = 80) -> list[dict]:
    """Search File: namespace and return original URLs + metadata in one pass."""
    candidates: list[dict] = []
    params: dict[str, str | int] = {
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": 6,
        "gsrlimit": min(50, limit),
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|size|mime",
        "iiurlwidth": 1280,
        "format": "json",
    }
    while len(candidates) < limit:
        response = session.get(
            "https://commons.wikimedia.org/w/api.php",
            params=params,
            headers=HEADERS,
            timeout=25,
        )
        response.raise_for_status()
        payload = response.json()
        pages = payload.get("query", {}).get("pages", {})
        if not pages:
            break
        for item in pages.values():
            title = item.get("title", "")
            info_list = item.get("imageinfo") or []
            if not info_list:
                continue
            info = info_list[0]
            mime = str(info.get("mime", ""))
            if not mime.startswith("image/"):
                continue
            metadata = info.get("extmetadata", {})
            description = metadata.get("ImageDescription", {}).get("value", "")
            license_name = metadata.get("LicenseShortName", {}).get("value", "")
            artist = metadata.get("Artist", {}).get("value", "")
            page_url = "https://commons.wikimedia.org/wiki/" + quote(title.replace(" ", "_"))
            download_url = info.get("thumburl") or info["url"]
            candidates.append(
                {
                    "title": title,
                    "image_url": download_url,
                    "source_page": page_url,
                    "description": (
                        f"{description} | License: {license_name} | Artist: {artist}"
                    ),
                    "width": int(info.get("width") or 0),
                    "height": int(info.get("height") or 0),
                    "search_query": query,
                }
            )
        cont = payload.get("continue", {})
        if "gsroffset" not in cont:
            break
        params["gsroffset"] = cont["gsroffset"]
    return candidates


def resolve_file_page(session: requests.Session, file_url: str) -> dict | None:
    title = unquote(urlparse(file_url).path.split("/wiki/")[-1])
    params = {
        "action": "query",
        "titles": title,
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|size|mime",
        "iiurlwidth": 1280,
        "format": "json",
    }
    response = session.get(
        "https://commons.wikimedia.org/w/api.php",
        params=params,
        headers=HEADERS,
        timeout=15,
    )
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", {})
    for item in pages.values():
        info_list = item.get("imageinfo") or []
        if not info_list:
            return None
        info = info_list[0]
        if not str(info.get("mime", "")).startswith("image/"):
            return None
        metadata = info.get("extmetadata", {})
        description = metadata.get("ImageDescription", {}).get("value", "")
        license_name = metadata.get("LicenseShortName", {}).get("value", "")
        artist = metadata.get("Artist", {}).get("value", "")
        return {
            "title": item.get("title", title),
            "image_url": info.get("thumburl") or info["url"],
            "source_page": file_url,
            "description": f"{description} | License: {license_name} | Artist: {artist}",
            "width": int(info.get("width") or 0),
            "height": int(info.get("height") or 0),
        }
    return None


def download_image(session: requests.Session, image_url: str, index: int) -> dict | None:
    last_error = None
    for attempt in range(4):
        try:
            response = session.get(image_url, headers=HEADERS, timeout=30)
            if response.status_code == 429:
                wait = 8 * (attempt + 1)
                log(f"Rate limited, sleeping {wait}s")
                time.sleep(wait)
                last_error = "429"
                continue
            response.raise_for_status()
            content = response.content
            if len(content) > MAX_BYTES:
                log(f"Skip oversized file ({len(content)} bytes)")
                return None
            image = Image.open(io.BytesIO(content)).convert("RGB")
            width, height = image.size
            if width < MIN_WIDTH or height < MIN_HEIGHT:
                return None
            filename = f"robot_arm_{index:04d}.jpg"
            image.save(RAW_DIR / filename, quality=92)
            return {
                "filename": filename,
                "width": width,
                "height": height,
                "image_url": image_url,
            }
        except Exception as error:
            last_error = error
            time.sleep(2 * (attempt + 1))
    log(f"Download failed: {last_error}")
    return None


def _load_existing_records() -> tuple[list[dict], set[str], set[str]]:
    records: list[dict] = []
    seen_pages: set[str] = set()
    seen_urls: set[str] = set()
    if CSV_PATH.exists():
        with CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                filename = row.get("filename", "")
                if filename and not (RAW_DIR / filename).exists():
                    continue
                records.append(row)
                if row.get("source_page"):
                    seen_pages.add(row["source_page"])
                if row.get("image_url"):
                    seen_urls.add(row["image_url"].split("?")[0])
    return records, seen_pages, seen_urls


def _write_csv(records: list[dict]) -> None:
    if not records:
        return
    fieldnames = list(records[0].keys())
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def collect_images(target: int = TARGET_IMAGES, use_playwright: bool = True) -> int:
    """Scrape until `target` images exist on disk. API is primary; Playwright is extra."""
    session = requests.Session()
    records, seen_pages, seen_urls = _load_existing_records()
    downloaded = len(list(RAW_DIR.glob("robot_arm_*.jpg")))
    next_index = _next_index()

    if downloaded >= target:
        log(f"Already have {downloaded} images (>= {target}). Skipping scrape.")
        return downloaded

    candidates: list[dict] = []

    if use_playwright:
        log("Playwright pass (one query, 20s budget)...")
        try:
            for url in playwright_file_pages(SEARCH_TERMS[0]):
                if url in seen_pages:
                    continue
                resolved = resolve_file_page(session, url)
                if resolved:
                    candidates.append(resolved)
            log(f"Playwright contributed {len(candidates)} file pages.")
        except Exception as error:
            log(f"Playwright unavailable, continuing with API only: {error}")

    for query in SEARCH_TERMS:
        if downloaded >= target:
            break
        log(f"API search: {query}")
        try:
            found = api_search_candidates(session, query, limit=70)
            time.sleep(1.0)
        except Exception as error:
            log(f"API search failed for {query}: {error}")
            time.sleep(5.0)
            found = []
        log(f"  hits: {len(found)}")
        candidates.extend(found)

    unique: list[dict] = []
    for item in candidates:
        page = item.get("source_page", "")
        url = (item.get("image_url") or "").split("?")[0]
        if page in seen_pages or url in seen_urls:
            continue
        seen_pages.add(page)
        seen_urls.add(url)
        unique.append(item)
    log(f"Unique new candidates: {len(unique)}")

    for item in tqdm(unique, desc="Downloading"):
        if downloaded >= target:
            break
        title = item.get("title") or ""
        description = item.get("description") or ""
        if not _is_relevant(title, description):
            continue
        if item.get("width") and item.get("height"):
            if item["width"] < MIN_WIDTH or item["height"] < MIN_HEIGHT:
                continue
        result = download_image(session, item["image_url"], next_index)
        if result is None:
            continue
        downloaded += 1
        next_index += 1
        records.append(
            {
                "filename": result["filename"],
                "width": result["width"],
                "height": result["height"],
                "title": title,
                "description": description,
                "search_query": item.get("search_query", ""),
                "source_page": item["source_page"],
                "image_url": result["image_url"],
            }
        )
        log(f"Downloaded {downloaded}/{target}: {result['filename']}")
        _write_csv(records)
        time.sleep(0.6)

    _write_csv(records)
    log(f"Scraping completed. Images on disk: {downloaded}")
    log(f"Metadata saved: {CSV_PATH}")
    if downloaded < target:
        log("WARNING: Target not reached. Re-run or add search terms.")
    return downloaded


def main() -> None:
    collect_images(TARGET_IMAGES)


if __name__ == "__main__":
    main()
