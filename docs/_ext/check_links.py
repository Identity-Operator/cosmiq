"""Checks every internal link of the built site: each relative href or src must name a file in
the build, and each #fragment an id in its page. External links (with a scheme, or starting
with //) are counted and skipped: this check never touches the network.

    python docs/_ext/check_links.py docs/_build/html
"""

import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


class Page(HTMLParser):
    """One HTML page's links (tag, attribute, value) and its ids."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[tuple[str, str]] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if value is None:
                continue
            if name in ("id", "name") and (name == "id" or tag == "a"):
                self.ids.add(value)
            if (tag, name) in {("a", "href"), ("link", "href"), ("img", "src"), ("script", "src")}:
                self.links.append((tag, value))


def parse(path: Path, cache: dict[Path, Page]) -> Page:
    if path not in cache:
        page = Page()
        page.feed(path.read_text(encoding="utf-8", errors="replace"))
        cache[path] = page
    return cache[path]


def check(root: Path) -> tuple[int, int, list[str]]:
    """(internal links checked, external links skipped, problems)."""
    cache: dict[Path, Page] = {}
    problems: list[str] = []
    internal = external = 0
    for html in sorted(root.rglob("*.html")):
        if html.relative_to(root).parts[0] == "_static":
            continue  # the theme's own assets (a Jinja macro file among them), not pages
        for tag, link in parse(html, cache).links:
            parts = urlsplit(link)
            if parts.scheme or link.startswith("//"):
                external += 1
                continue
            if tag == "a" and not parts.path and not parts.fragment:
                continue  # href="" or "?query"
            internal += 1
            target = html if not parts.path else (html.parent / unquote(parts.path)).resolve()
            if target.is_dir():
                target = target / "index.html"
            where = html.relative_to(root)
            if not target.is_relative_to(root):
                problems.append(f"{where}: {link} -> outside the site")
                continue
            if not target.is_file():
                problems.append(f"{where}: {link} -> missing file")
                continue
            if parts.fragment and target.suffix == ".html":
                fragment = unquote(parts.fragment)
                if fragment not in parse(target, cache).ids:
                    problems.append(f"{where}: {link} -> no id {fragment!r}")
    return internal, external, problems


def main(argv: list[str]) -> int:
    root = Path(argv[1] if len(argv) > 1 else "docs/_build/html").resolve()
    internal, external, problems = check(root)
    for problem in problems:
        print(problem)
    print(f"{internal} internal links checked, {external} external skipped, {len(problems)} broken")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
