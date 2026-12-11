"""Small, cached Libre Pathology text corpus for the ARCH notebook.

Run `python libre_pathology_rag.py --build` to download the fixed topic list.
No ARCH images, captions, answers, or existing results are modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser

BASE_URL = "https://librepathology.org"
USER_AGENT = "ARCH-Research-RAG/1.0"
DEFAULT_TOPICS = [
    "Breast pathology", "Cardiovascular pathology", "Dermatopathology",
    "Endocrine pathology", "Gastrointestinal pathology", "Gynecologic pathology",
    "Hematopathology", "Head and neck pathology", "Lymph node pathology",
    "Medical kidney pathology", "Neuropathology", "Pediatric pathology",
    "Pulmonary pathology", "Placental pathology", "Soft tissue pathology",
    "Urological pathology", "Immunohistochemical staining", "Stains",
    "Basal cell carcinoma", "Squamous cell carcinoma",
    "Colorectal adenocarcinoma", "Renal cell carcinoma",
    "Prostate adenocarcinoma", "Chronic gastritis",
    "Acute inflammation", "Granulomatous inflammation", "Tuberculosis",
    "Lung adenocarcinoma", "Ductal carcinoma in situ", "Invasive breast carcinoma",
]


class ArticleParser(HTMLParser):
    """Extract article text without navigation, images, scripts, or references."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.root_depth = None
        self.skip_depth = None
        self.buffer = []
        self.blocks = []
        self.licenses = set()
        self.permalink = None
        self.stopped = False

    def flush(self):
        value = re.sub(r"\s+", " ", " ".join(self.buffer)).strip()
        if value:
            self.blocks.append(value)
        self.buffer = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        href = attrs.get("href", "")
        if "creativecommons.org/licenses/" in href:
            self.licenses.add(href)
        if "oldid=" in href and self.permalink is None:
            self.permalink = href
        if tag in {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}:
            if self.root_depth is not None:
                self.buffer.append(" ")
            return
        self.stack.append(tag)
        classes = set(attrs.get("class", "").split())
        if self.root_depth is None and "mw-parser-output" in classes:
            self.root_depth = len(self.stack)
        if self.root_depth is None or self.stopped:
            return
        if self.skip_depth is None and (
            tag in {"script", "style", "figure", "sup"}
            or classes & {"toc", "navbox", "reflist", "references", "mw-editsection", "gallery", "thumb"}
        ):
            self.skip_depth = len(self.stack)
        if self.skip_depth is None and tag in {"p", "li", "h2", "h3", "h4", "tr"}:
            self.flush()

    def handle_endtag(self, tag):
        if tag not in self.stack:
            return
        index = len(self.stack) - 1 - self.stack[::-1].index(tag)
        depth = index + 1
        if self.root_depth is not None and self.skip_depth is None:
            if tag in {"p", "li", "h2", "h3", "h4", "tr"}:
                self.flush()
                if tag == "h2" and self.blocks and self.blocks[-1].casefold() in {
                    "references", "external links", "see also"
                }:
                    self.blocks.pop()
                    self.stopped = True
        if self.skip_depth is not None and depth <= self.skip_depth:
            self.skip_depth = None
        if self.root_depth is not None and depth <= self.root_depth:
            self.flush()
            self.root_depth = None
        self.stack = self.stack[:index]

    def handle_data(self, data):
        if self.root_depth is not None and self.skip_depth is None and not self.stopped:
            self.buffer.append(data)


def fetch(url):
    with urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=45) as response:
        if urlparse(response.url).hostname not in {"librepathology.org", "www.librepathology.org"}:
            raise ValueError("Unexpected redirect away from Libre Pathology")
        return response.read().decode("utf-8", errors="replace")


def build_knowledge_base(directory, topics=None):
    """Build a versioned text snapshot; reuse successfully cached pages on retry."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cache = directory / "pages"
    cache.mkdir(exist_ok=True)
    selected = list(DEFAULT_TOPICS if topics is None else topics)
    records, failures = [], []
    robots = None

    for title in selected:
        url = BASE_URL + "/wiki/" + quote(title.replace(" ", "_"), safe="")
        slug = hashlib.sha256(url.encode()).hexdigest()[:16]
        cached = cache / f"{slug}.json"
        try:
            if cached.exists():
                record = json.loads(cached.read_text(encoding="utf-8"))
            else:
                if robots is None:
                    robots = RobotFileParser()
                    try:
                        robots.parse(fetch(BASE_URL + "/robots.txt").splitlines())
                    except HTTPError as error:
                        if error.code != 404:
                            raise RuntimeError("Cannot check robots.txt; no pages downloaded.") from error
                        robots.parse([])
                if not robots.can_fetch(USER_AGENT, url):
                    raise ValueError("robots.txt does not permit this page")
                html = fetch(url)
                parser = ArticleParser()
                parser.feed(html)
                parser.close()
                parser.flush()
                text = "\n\n".join(parser.blocks)
                if len(text.split()) < 50:
                    raise ValueError("Too little article text; page was not indexed")
                if not parser.licenses:
                    raise ValueError("No license link found; page was not indexed")
                permalink = parser.permalink or url
                if permalink.startswith("/"):
                    permalink = BASE_URL + permalink
                record = {
                    "title": title, "source_url": url, "permanent_url": permalink,
                    "attribution": f"Libre Pathology contributors, {title}",
                    "license_urls": sorted(parser.licenses),
                    "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                    "text": text,
                    "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                }
                cached.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
                time.sleep(1.5)
            records.append(record)
            print(f"Ready: {title} ({len(record['text'].split())} words)", flush=True)
        except Exception as error:
            failures.append({"title": title, "url": url, "error": str(error)})
            print(f"Skipped: {title}: {error}", flush=True)

    with (directory / "documents.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    (directory / "download_report.json").write_text(json.dumps({
        "requested": selected, "downloaded": len(records), "failures": failures,
    }, indent=2), encoding="utf-8")
    (directory / "ATTRIBUTION.txt").write_text(
        "Text excerpts from Libre Pathology contributors. Source and license URLs "
        "are recorded per document. Extraction omits images and reformats text.\n"
        "Site footer currently displays CC BY-NC-SA 4.0; the older copyright page "
        "also mentions 3.0. Honor page-specific notices.\n"
        "https://librepathology.org/wiki/Libre_Pathology:Copyrights\n",
        encoding="utf-8",
    )
    if not records:
        raise RuntimeError("No documents downloaded. See download_report.json.")
    return records


def chunk_documents(documents, words=180, overlap=35):
    if not 0 <= overlap < words:
        raise ValueError("Require 0 <= overlap < words")
    chunks = []
    for document in documents:
        tokens = document["text"].split()
        for start in range(0, len(tokens), words - overlap):
            text = " ".join(tokens[start:start + words])
            if len(text.split()) < 25:
                continue
            chunks.append({
                **{k: v for k, v in document.items() if k != "text"},
                "chunk_id": f"{document['text_sha256'][:16]}:{start}",
                "text": text,
            })
    return chunks


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--build", action="store_true")
    cli.add_argument("--directory", default="arch100/rag/libre_pathology")
    args = cli.parse_args()
    if args.build:
        docs = build_knowledge_base(args.directory)
        chunks = chunk_documents(docs)
        with (Path(args.directory) / "chunks.jsonl").open("w", encoding="utf-8") as handle:
            for chunk in chunks:
                handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        print(f"Built {len(docs)} pages, {len(chunks)} chunks.")
