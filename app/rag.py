"""
Hybrid retrieval with LangChain: Gemini embeddings (meaning) + BM25 (keywords),
stored in Qdrant and merged with Reciprocal Rank Fusion. Build the index with embed.py.
"""
import json
import os
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from functools import lru_cache
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode, SparseEmbeddings, SparseVector
from qdrant_client import QdrantClient
from dotenv import load_dotenv
load_dotenv()

DATA = Path(os.getenv("KNOWLEDGE_FILE", Path(__file__).resolve().parent.parent / "data/processed/knowledge.jsonl"))
COLLECTION = "fastapi_docs_bge_v1"
MODEL = "BAAI/bge-small-en-v1.5"
DIM = 384

STOP = set("""a an the and or of to in on for with at by from is are was were be it its this that these those
as about into than then there here what which who when where why how do does did can could should would will
i me my we our you your they them their please tell give show explain use using""".split())


def load_docs(path=DATA):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def page_content(doc):
    return f"{doc['title']}\n\n{doc['text']}"


def tokenize(text):
    out = []
    for t in re.findall(r"[a-z0-9_]+", text.lower()):
        for p in [t] + (t.split("_") if "_" in t else []):
            if p in STOP or (len(p) < 2 and not p.isdigit()):
                continue
            if len(p) > 3 and p.endswith("s") and not p.endswith("ss"):
                p = p[:-1]
            out.append(p)
    return out


class BM25Sparse(SparseEmbeddings):
    """BM25 term weights for LangChain. Qdrant adds the IDF part."""

    def __init__(self, docs):
        self.avg_len = sum(len(tokenize(page_content(d))) for d in docs) / len(docs)

    @staticmethod
    def _vector(weights):
        merged = defaultdict(float)
        for token, weight in weights:
            merged[zlib.crc32(token.encode())] += weight
        return SparseVector(indices=list(merged), values=list(merged.values()))

    def embed_documents(self, texts):
        vectors = []
        for text in texts:
            tokens = tokenize(text)
            norm = 1.2 * (0.25 + 0.75 * len(tokens) / self.avg_len)
            vectors.append(self._vector((t, tf * 2.2 / (tf + norm)) for t, tf in Counter(tokens).items()))
        return vectors

    def embed_query(self, text):
        return self._vector((t, 1.0) for t in set(tokenize(text)))


def qdrant_client():
    return QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.getenv("QDRANT_API_KEY"), timeout=60)


def gemini_embeddings():
    return GoogleGenerativeAIEmbeddings(model=MODEL, output_dimensionality=DIM)  # reads GEMINI_API_KEY


def vector_store(client, dense, sparse, mode=RetrievalMode.HYBRID):
    return QdrantVectorStore(
        client=client, collection_name=COLLECTION, retrieval_mode=mode,
        embedding=dense, vector_name="dense",
        sparse_embedding=sparse, sparse_vector_name="bm25",
        validate_collection_config=False)
@lru_cache(maxsize=1)
def local_embeddings():
    return HuggingFaceEmbeddings(
        model_name=MODEL,
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": 32
        },
        query_encode_kwargs={
            "prompt": "Represent this sentence for searching relevant passages: ",
            "normalize_embeddings": True
        }
    )

class Index:
    MODES = {"hybrid": RetrievalMode.HYBRID, "dense": RetrievalMode.DENSE, "bm25": RetrievalMode.SPARSE}

    def __init__(self, path=DATA, client=None, dense=None):
        self.docs = load_docs(path)
        self.sources = sorted({d["source"] for d in self.docs})
        client = client or qdrant_client()
        dense = dense or local_embeddings()
        sparse = BM25Sparse(self.docs)
        self.stores = {name: vector_store(client, dense, sparse, mode) for name, mode in self.MODES.items()}

    def search(self, question, k=5, history_hint="", company=None, mode="hybrid"):
        """Return (chunks, source). mode: hybrid, dense or bm25. `company` is unused."""
        query = f"{question} {history_hint}".strip()
        picked, per_page = [], defaultdict(int)
        for doc in self.stores[mode].similarity_search(query, k=30):
            page = doc.metadata["url"].split("#")[0]
            if per_page[page] < 2:
                per_page[page] += 1
                picked.append(doc.metadata)
            if len(picked) == k:
                break
        return picked, "fastapi"
