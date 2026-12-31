"""Build data/processed/knowledge.jsonl from the FastAPI docs."""
import json
import re
from pathlib import Path

DOCS = Path("data/raw/fastapi_docs")
CODE = Path("data/raw/docs_src")
OUT = Path("data/processed/knowledge.jsonl")
URL_BASE = "https://fastapi.tiangolo.com/"
MAX_CHARS = 2000
SKIP = {"release-notes.md", "fastapi-people.md", "external-links.md", "newsletter.md",
        "translation-banner.md", "agent-banner.md", "management.md"}

INCLUDE = re.compile(r"\{\*\s*\.\./\.\./docs_src/(\S+).*?\*\}")
HEADING = re.compile(r"^(#{1,4})\s+(.*?)\s*(\{\s*#[\w-]+\s*\})?$")


def inline_code(match):
    """Replace a {* ../../docs_src/x.py *} pointer with the actual code."""
    path = CODE / match.group(1)
    if not path.exists():
        raise SystemExit(f"Missing {path}. Copy the docs_src folder first.")
    return f"```python\n{path.read_text(encoding='utf-8').strip()}\n```"


def sections(text):
    """Split at headings, ignoring '#' comments inside code blocks."""
    title, anchor, buf, fenced = "", "", [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        m = None if fenced else HEADING.match(line)
        if m:
            yield title, anchor, "\n".join(buf).strip()
            title = m.group(2).replace("`", "")
            anchor = (m.group(3) or "").strip("{} ")
            buf = []
        else:
            buf.append(line)
    yield title, anchor, "\n".join(buf).strip()


def split_long(text):
    """Split long sections on blank lines, never inside a code block."""
    blocks, buf, fenced = [], [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        if not line.strip() and not fenced:
            blocks.append("\n".join(buf))
            buf = []
        else:
            buf.append(line)
    blocks.append("\n".join(buf))
    piece = ""
    for block in filter(str.strip, blocks):
        if piece and len(piece) + len(block) > MAX_CHARS:
            yield piece.strip()
            piece = ""
        piece += block + "\n\n"
    if piece.strip():
        yield piece.strip()


def main():
    chunks = []
    for path in sorted(DOCS.rglob("*.md")):
        if path.name.startswith("_") or path.name in SKIP:
            continue
        rel = path.relative_to(DOCS).as_posix().removesuffix(".md")
        page = "" if rel == "index" else rel.removesuffix("/index") + "/"
        text = INCLUDE.sub(inline_code, path.read_text(encoding="utf-8"))
        page_title = ""
        for heading, anchor, body in sections(text):
            page_title = page_title or heading
            if len(body) < 40:
                continue
            title = heading if heading == page_title else f"{page_title} - {heading}"
            url = URL_BASE + page + anchor
            for piece in split_long(body):
                chunks.append({"text": piece, "title": title, "url": url,
                               "source": "fastapi", "type": rel.split("/")[0] if "/" in rel else "page"})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks), encoding="utf-8")
    print(f"{len(chunks)} chunks written to {OUT}")


if __name__ == "__main__":
    main()