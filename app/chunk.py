"""Build data/processed/knowledge.jsonl from the FastAPI docs."""
import json
import re
from pathlib import Path

import tiktoken
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

DOCS = Path("data/raw/fastapi_docs")
CODE = Path("data/raw/docs_src")
OUT = Path("data/processed/knowledge.jsonl")
URL_BASE = "https://fastapi.tiangolo.com/"
MIN_TOKENS = 256
MAX_TOKENS = 512
OVERLAP = 50
ENC = tiktoken.get_encoding("cl100k_base")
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


SPLITTER = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base",
    chunk_size=MAX_TOKENS,
    chunk_overlap=OVERLAP,
    separators=RecursiveCharacterTextSplitter.get_separators_for_language(Language.MARKDOWN),
    is_separator_regex=True,
)


def headings(text):
    """(position, title, anchor) for every heading, ignoring '#' inside code blocks."""
    found, pos, fenced = [], 0, False
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        m = None if fenced else HEADING.match(line.rstrip())
        if m:
            found.append((pos, m.group(2).replace("`", ""), (m.group(3) or "").strip("{} ")))
        pos += len(line)
    return found


def main():
    chunks = []
    for path in sorted(DOCS.rglob("*.md")):
        if path.name.startswith("_") or path.name in SKIP:
            continue
        rel = path.relative_to(DOCS).as_posix().removesuffix(".md")
        page = "" if rel == "index" else rel.removesuffix("/index") + "/"
        text = INCLUDE.sub(inline_code, path.read_text(encoding="utf-8"))
        marks = headings(text)
        page_title = marks[0][1] if marks else path.stem
        start = -1
        for piece in SPLITTER.split_text(text):
            start = text.find(piece, start + 1)
            # the section the chunk starts in, or the one it opens with
            seen = [m for m in marks if m[0] <= max(start, 0)]
            _, heading, anchor = seen[-1] if seen else (0, page_title, "")
            title = page_title if heading == page_title else f"{page_title} - {heading}"
            chunks.append({"text": piece, "title": title, "url": URL_BASE + page + anchor,
                           "source": "fastapi", "type": rel.split("/")[0] if "/" in rel else "page"})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks), encoding="utf-8")
    sizes = sorted(len(ENC.encode(c["text"])) for c in chunks)
    in_range = sum(MIN_TOKENS <= n <= MAX_TOKENS for n in sizes)
    print(f"{len(chunks)} chunks written to {OUT}")
    print(f"tokens: median {sizes[len(sizes) // 2]}, max {sizes[-1]}, "
          f"{in_range} in {MIN_TOKENS}-{MAX_TOKENS}, {sum(n < MIN_TOKENS for n in sizes)} smaller")


if __name__ == "__main__":
    main()