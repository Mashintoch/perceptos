"""Fetch the benchmark test images from Wikimedia Commons and record their licences.

Each file's licence is read from the Commons API at fetch time (extmetadata), not
assumed. A file whose licence is not on ALLOWED_LICENCES is skipped and reported.
Images are downloaded as 1280px-wide thumbnails (a typical API upload size) into
<out>/images/ and are NOT committed. images.json (beside this script) is the
committed record: source page, licence, author, URL and SHA-256 of each file.

Usage:
    python fetch_images.py                # writes ./data/images/*.jpg and refreshes images.json
    python fetch_images.py --out /tmp/x   # somewhere else
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "images.json"
UA = {"User-Agent": "perceptos-bench/1.0 (benchmark image fetcher; python-urllib)"}
API = "https://commons.wikimedia.org/w/api.php"
WIDTH = 1280

# Licences that allow commercial use and redistribution of a copy.
ALLOWED_LICENCES = {"CC0", "Public domain", "CC BY 2.0", "CC BY 3.0", "CC BY 4.0",
                    "CC BY-SA 2.0", "CC BY-SA 3.0", "CC BY-SA 4.0"}

# name -> (Commons file title, what it exercises)
IMAGES = {
    "street": ("File:Pedestrians on a crosswalk (Unsplash).jpg", "people, crossing, cars: detect/segment/classify/moderate/depth"),
    "storefront": ("File:Pellini Coffee storefront with parked scooter in Ningbo, China.jpg", "signage text and a scooter: ocr/detect/depth"),
    "sign": ("File:Senator Restaurant neon sign and storefront - Toronto, Canada.jpg", "neon and painted text: ocr"),
    "group": ("File:Group selfie (15843999891).jpg", "several close faces: faces"),
    "crowd": ("File:NASA Group 21.jpg", "many small faces in rows: faces/detect"),
    "runner": ("File:Running in a park in Brussels - 2023 - P060598-109033.jpg", "one full-body person: pose"),
}


def _strip(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def commons_info(title: str) -> dict:
    p = {"action": "query", "format": "json", "titles": title, "prop": "imageinfo",
         "iiprop": "url|size|extmetadata|mime", "iiurlwidth": str(WIDTH),
         "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|Credit|UsageTerms"}
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(p), headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        pages = json.load(r)["query"]["pages"]
    page = next(iter(pages.values()))
    if "imageinfo" not in page:
        raise RuntimeError(f"not found on Commons: {title}")
    ii = page["imageinfo"][0]
    md = ii.get("extmetadata", {})
    return {
        "licence": _strip(md.get("LicenseShortName", {}).get("value", "")),
        "licence_url": _strip(md.get("LicenseUrl", {}).get("value", "")),
        "author": _strip(md.get("Artist", {}).get("value", ""))[:200],
        "credit": _strip(md.get("Credit", {}).get("value", ""))[:200],
        "page": ii["descriptionurl"],
        "download_url": ii.get("thumburl") or ii["url"],
        "original_size": [ii["width"], ii["height"]],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "data"), help="output dir (images go in <out>/images)")
    args = ap.parse_args()
    img_dir = Path(args.out) / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    old = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    records, skipped = {}, []
    for name, (title, purpose) in IMAGES.items():
        info = commons_info(title)
        if info["licence"] not in ALLOWED_LICENCES:
            skipped.append((name, title, info["licence"]))
            continue
        req = urllib.request.Request(info["download_url"], headers=UA)
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        path = img_dir / f"{name}.jpg"
        path.write_bytes(data)
        sha = hashlib.sha256(data).hexdigest()
        prev = old.get("images", {}).get(name, {}).get("sha256")
        if prev and prev != sha:
            print(f"note: {name} differs from the recorded SHA-256 (Commons re-rendered the thumbnail?)", file=sys.stderr)
        records[name] = {"title": title, "purpose": purpose, **info, "file": f"{name}.jpg",
                         "bytes": len(data), "sha256": sha}
        print(f"{name:11} {info['licence']:14} {len(data)//1024:5d} KB  {title}")
        time.sleep(0.5)

    manifest = {
        "note": "Benchmark images. Licences read from the Wikimedia Commons API at fetch time. "
                "Images are not committed; run fetch_images.py to download them.",
        "fetched": time.strftime("%Y-%m-%d"),
        "width": WIDTH,
        "images": records,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, title, lic in skipped:
        print(f"SKIPPED {name}: licence {lic!r} not allowed ({title})", file=sys.stderr)
    return 1 if skipped else 0


if __name__ == "__main__":
    sys.exit(main())
