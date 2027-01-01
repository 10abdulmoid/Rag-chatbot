"""Embed every chunk into Qdrant with LangChain. Safe to re-run: stored chunks are skipped."""
import sys
import time
import uuid
from pathlib import Path

from langchain_core.documents import Document
from qdrant_client import models

sys.path.insert(0, str(Path(__file__).parent / "app"))
from rag import (COLLECTION, DIM, BM25Sparse, load_docs, page_content,
                 qdrant_client, vector_store, local_embeddings)

BATCH = 1000


def add_with_retry(store, documents, ids, retries=8, batch_size=128):
    for attempt in range(retries):
        try:
            return store.add_documents(documents, ids=ids, batch_size=batch_size)

        except Exception as error:
            message = str(error).lower()

            rate_limited = any(s in message for s in (
                "429",
                "rate limit",
                "ratelimit",
                "resource_exhausted"
            ))

            network_error = any(s in message for s in (
                "getaddrinfo failed",
                "name or service not known",
                "temporary failure in name resolution",
                "connection refused",
                "connection reset",
                "connecterror",
                "timed out"
            ))

            server_error = any(s in message for s in (
                "500", "503"
            ))

            if not (rate_limited or network_error or server_error):
                raise

            if attempt == retries - 1:
                raise

            wait = 60 if rate_limited else min(15 * 2 ** attempt, 120)

            print(
                f"  Connection/API issue: {type(error).__name__}. "
                f"Retrying in {wait}s ({attempt + 1}/{retries})..."
            )

            time.sleep(wait)
            
def main(client=None, dense=None):
    docs = load_docs()
    client = client or qdrant_client()

    if not client.collection_exists(COLLECTION):
        client.create_collection(
            COLLECTION,
            vectors_config={
                "dense": models.VectorParams(
                    size=DIM,
                    distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={
                "bm25": models.SparseVectorParams(
                    modifier=models.Modifier.IDF
                )
            }
        )
        print(f"Created Qdrant collection: {COLLECTION}")

    store = vector_store(
        client,
        dense or local_embeddings(),
        BM25Sparse(docs)
    )

    # Generate deterministic IDs for every chunk
    wanted = {
        str(uuid.uuid5(
            uuid.NAMESPACE_URL,
            d["url"] + page_content(d)
        )): d
        for d in docs
    }

    # Fetch existing IDs from Qdrant
    stored, offset = set(), None

    while True:
        points, offset = client.scroll(
            COLLECTION,
            limit=1000,
            offset=offset,
            with_payload=False,
            with_vectors=False
        )

        stored.update(str(p.id) for p in points)

        if offset is None:
            break

    # Remove chunks that no longer exist in knowledge.jsonl
    stale = list(stored - wanted.keys())

    if stale:
        client.delete(
            COLLECTION,
            points_selector=models.PointIdsList(points=stale)
        )
        print(f"Removed {len(stale)} stale chunks")

    # Find chunks that still need embedding
    todo = [i for i in wanted if i not in stored]

    print(f"{len(docs)} chunks, {len(todo)} to embed")

    # Embed and upload in batches
    for start in range(0, len(todo), BATCH):
        ids = todo[start:start + BATCH]

        documents = [
            Document(
                page_content=page_content(wanted[i]),
                metadata=wanted[i]
            )
            for i in ids
        ]

        add_with_retry(store, documents, ids)

        print(f"  {start + len(ids)}/{len(todo)}")
        if start + BATCH < len(todo):
            time.sleep(22)

    print(f"Qdrant now holds {client.count(COLLECTION).count} chunks")


if __name__ == "__main__":
    main()
