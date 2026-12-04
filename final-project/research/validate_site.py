"""Check built E-Eye routes, local targets, SVG figures and fragment anchors."""

import argparse
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit
import xml.etree.ElementTree as ET


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []
        self.ids = set()
        self.headings = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.add(a["id"])
        if tag == "h1":
            self.headings += 1
        key = {"a": "href", "img": "src"}.get(tag)
        if key and a.get(key):
            self.targets.append((tag, a[key]))


def check(root):
    prefix = "/My_DS_Portfolio/"
    names = [
        "eeye-" + s
        for s in ["proposal", "data", "design", "results", "case-study", "part3"]
    ]
    names.extend(
        [
            "readme",
            "research-audit",
            "experiment-plan",
            "experiment-log",
            "results-summary",
            "literature",
            "limitations",
        ]
    )
    cache = {}

    def parse(path):
        if path not in cache:
            page = Page()
            page.feed(path.read_text())
            cache[path] = page
        return cache[path]

    links, images = 0, set()
    for name in names:
        src = root / name / "index.html"
        page = parse(src)
        if not page.headings:
            raise ValueError(f"Missing heading in {name}")
        for tag, target in page.targets:
            url = urlsplit(
                urljoin("https://local.invalid" + prefix + name + "/", target)
            )
            if url.netloc != "local.invalid":
                continue
            if not url.path.startswith(prefix):
                raise ValueError(f"Outside Pages prefix on {name}: {target}")
            dest = root / unquote(url.path.removeprefix(prefix))
            if dest.is_dir():
                dest = dest / "index.html"
            if not dest.is_file():
                raise ValueError(f"Missing target on {name}: {target}")
            if (
                url.fragment
                and dest.suffix == ".html"
                and unquote(url.fragment) not in parse(dest).ids
            ):
                raise ValueError(f"Missing anchor on {name}: {target}")
            if tag == "img" and dest.suffix == ".svg":
                ET.parse(dest)
                images.add(dest.name)
            links += 1
    print(
        f"{len(names)} E-Eye pages, {links} local link/image occurrences, {len(images)} distinct SVG assets verified."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("html", type=Path)
    check(p.parse_args().html)
