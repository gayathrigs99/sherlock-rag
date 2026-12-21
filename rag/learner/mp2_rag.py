"""MP2 · Mini-RAG — Starter Template
====================================

You'll build a complete RAG pipeline over the Sherlock Holmes corpus in this
file. Fill in every TODO. The reference solution is ~250 lines, but yours can
be shorter or longer — what matters is that it works end-to-end.

Pipeline you're building:
    corpus/*.txt  →  chunks  →  embeddings  →  Qdrant
                                                  ↓
                              question  →  retrieve  →  answer + citations

Run sequence (once you've filled in the TODOs):
    pip install -r requirements.txt
    source .env                 # exports your OpenAI + Qdrant credentials
    python mp2_rag.py ingest    # builds the collection (run once)
    python mp2_rag.py ask       # interactive Q&A loop
    python mp2_rag.py validate  # runs against data/predefined_questions.jsonl

Tip: get the CORE pipeline working FIRST (Steps 1-7 below), THEN come back to
polish and add your 3 questions. Don't try to perfect each step before moving
on — you'll learn more from a rough end-to-end loop than a polished half.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from openai import OpenAI
from glob import glob
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# ─── Configuration ──────────────────────────────────────────────────────

CORPUS_DIR        = Path(__file__).parent / "corpus"
DATA_DIR          = Path(__file__).parent / "data"
COLLECTION_NAME   = "mp2_sherlock"
EMBEDDING_MODEL   = "text-embedding-3-small"
EMBEDDING_DIM     = 1536
CHAT_MODEL        = "gpt-4o-mini"
TARGET_CHUNK_SIZE = 500   # characters
CHUNK_OVERLAP     = 80    # characters

openai = OpenAI()
qdrant_client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY"),
)


# ─── Step 1: Load the corpus ────────────────────────────────────────────

def load_corpus(corpus_dir: Path) -> list[dict[str, Any]]:
    """Read every .txt file in the corpus directory.

    Returns a list of dicts, each with: source (filename), title (first line),
    and text (full content).

    TODO:
      - Iterate over every *.txt file in corpus_dir (use Path.glob)
      - For each file, read its text and extract the first non-empty line as title
      - Return the list of doc dicts
    """
    # TODO: your code here
    docs=[]
    for path in sorted(CORPUS_DIR.glob("*.txt")):
        text=path.read_text(encoding="utf-8")
        title=next((line.strip() for line in text.splitlines() if line.strip()),"")
        docs.append({"source": path.name, "title": title, "text": text})
    return docs

def _is_header(paragraph:str)->bool:
    """Heuristic: a short single line with no terminal punctuation."""
    if "\n" in paragraph or len(paragraph)>60:
        return False
    return not paragraph.endswith((".", "!", "?", ",", ";", ":", '"', "'", "”", "’"))

def _split_long(paragraph:str)->list[str]:
    """Split an oversized paragraph into windows of TARGET_CHUNK_SIZE."""
    if(len(paragraph)<TARGET_CHUNK_SIZE):
        return [paragraph]
    pieces,start=[],0
    step=TARGET_CHUNK_SIZE-CHUNK_OVERLAP
    while start<len(paragraph):
        pieces.append(paragraph[start:start+TARGET_CHUNK_SIZE])
        start+=step
    return pieces


# ─── Step 2: Chunk each document ────────────────────────────────────────

def chunk_document(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a document into smaller chunks.

    Each chunk should be a dict with: source, title, section, text.

    Approach (your choice):
      - Simple: fixed-size windows (split text into N-character chunks with overlap)
      - Smarter: split on paragraph boundaries (\\n\\n), then pack paragraphs
        into chunks up to TARGET_CHUNK_SIZE characters

    The reference solution uses the smarter approach, plus heuristic
    section-header detection (short lines without terminal punctuation).
    Either approach is acceptable.

    TODO:
      - Pick an approach
      - Implement it
      - Return list of chunk dicts
    """
    # TODO: your code here
    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", doc["text"]) if p.strip()]

    chunks: list[dict[str, Any]] = []
    section = "Introduction"
    buf = ""

    def flush() -> str:
        """Emit the current buffer as a chunk; return the overlap tail."""
        nonlocal buf
        text = buf.strip()
        if text:
            chunks.append({
                "source": doc["source"],
                "title": doc["title"],
                "section": section,
                "text": text,
            })
        tail = text[-CHUNK_OVERLAP:] if text else ""
        buf = ""
        return tail

    for raw in raw_paragraphs:
        if raw == doc["title"]:
            continue  # skip the title line itself
        if _is_header(raw):
            flush()
            section = raw
            continue

        paragraph = " ".join(raw.split())  # collapse hard-wrapped lines
        for piece in _split_long(paragraph):
            if buf and len(buf) + len(piece) + 2 > TARGET_CHUNK_SIZE:
                tail = flush()
                buf = f"{tail} {piece}" if tail else piece
            else:
                buf = f"{buf}\n\n{piece}" if buf else piece

    flush()
    return chunks


# ─── Step 3: Embed text ─────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed a list of texts using OpenAI's embedding model.

    Returns a list of 1536-dim float vectors (same order as inputs).

    TODO:
      - Call openai.embeddings.create with EMBEDDING_MODEL and the texts
      - Extract the embedding vectors from the response
    """
    # TODO: your code here
    vectors: list[list[float]] = []
    BATCH = 100
    for i in range(0, len(texts), BATCH):
        batch = texts[i:i + BATCH]
        resp = openai.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        vectors.extend(item.embedding for item in resp.data)
    return vectors


# ─── Step 4: Set up the Qdrant collection ───────────────────────────────

def setup_collection() -> None:
    # TODO: your code here
    if qdrant_client.collection_exists(COLLECTION_NAME):
        qdrant_client.delete_collection(COLLECTION_NAME)
    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=EMBEDDING_DIM,distance=Distance.COSINE
        )
    )

# ─── Step 5: Ingest chunks into Qdrant ──────────────────────────────────
def _point_id(chunk:dict[str,Any])->str:
    """Deterministic UUID, so re-ingesting the same chunk overwrites instead of duplicating."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk['source']}|{chunk['text']}"))

def ingest_chunks(chunks: list[dict[str, Any]]) -> None:
    """Embed every chunk and upsert into Qdrant.

    TODO:
      - Call embed_texts on the chunk texts
      - Build PointStruct objects (id=uuid, vector, payload=chunk dict)
      - qdrant.upsert
    """
    BATCH = 100
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i + BATCH]
        vectors = embed_texts([c["text"] for c in batch])
        points = [
            PointStruct(id=_point_id(c), vector=vec, payload=c)
            for c, vec in zip(batch, vectors)
        ]
        qdrant_client.upsert(collection_name=COLLECTION_NAME, points=points)

def _load_store() -> None:
    """Load the index and metadata from disk the first time they're needed."""
    global _index, _chunks
    if _index is not None and _chunks:
        return
    if not INDEX_PATH.exists() or not CHUNKS_PATH.exists():
        raise RuntimeError("No index found. Run: python mp2_rag.py ingest")
    _index = faiss.read_index(str(INDEX_PATH))
    _chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))


# ─── Step 6: Retrieve ───────────────────────────────────────────────────

def retrieve(query: str, k: int = 3) -> list[dict[str, Any]]:
    """Retrieve top-k chunks for a query.

    TODO:
      - Embed the query
      - qdrant.search with the query vector, limit=k
      - Return list of chunk dicts (include score for citations)
    """
    # TODO: your code here
    qvec = embed_texts([query])[0]
    response = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=qvec,
        limit=k,
        with_payload=True,
    )
    return [{**point.payload, "score": point.score} for point in response.points]


# ─── Step 7: Generate the answer ────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful assistant answering questions about a small
collection of Sherlock Holmes stories. You will be given the user's question and
several relevant excerpts. Use ONLY the provided excerpts to answer. If the
excerpts don't contain the answer, say so plainly. Cite the source (story title
+ section) in your answer."""


def answer(question: str, k: int = 3) -> dict[str, Any]:
    """End-to-end: retrieve, format context, call LLM, return result.

    TODO:
      - Call retrieve(question, k=k)
      - Format the retrieved chunks into a context string
        (include "[Source: <title> — <section>]" before each)
      - Call openai.chat.completions.create with SYSTEM_PROMPT and the user message
      - Return dict with: question, answer, citations, latency_ms
    """
    start = time.perf_counter()

    hits = retrieve(question, k=k)
    context = "\n\n".join(
        f"[Source: {h['title']} — {h['section']}]\n{h['text']}" for h in hits
    )

    resp = openai.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}\n\nExcerpts:\n{context}"},
        ],
    )

    return {
        "question": question,
        "answer": resp.choices[0].message.content,
        "citations": [
            {
                "source": h["source"],
                "title": h["title"],
                "section": h["section"],
                "score": h["score"],
            }
            for h in hits
        ],
        "latency_ms": int((time.perf_counter() - start) * 1000),
    }


# ─── Validation harness (provided — do not modify) ──────────────────────

def validate_against(jsonl_path: Path) -> None:
    questions = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    print(f"\n  Validating {len(questions)} questions from {jsonl_path.name}…\n")

    hits = 0
    for q in questions:
        result = answer(q["question"], k=3)
        cited_sources = {cit["source"] for cit in result["citations"]}
        source_hit = q["expected_source"] in cited_sources

        ans_lower = result["answer"].lower()
        facts_hit = sum(1 for fact in q.get("expected_facts", []) if fact.lower() in ans_lower)
        facts_total = len(q.get("expected_facts", []))

        verdict = "✓" if source_hit else "✗"
        print(f"  {verdict} {q['id']}")
        print(f"      Q: {q['question']}")
        print(f"      Cited: {', '.join(cited_sources)}")
        print(f"      Expected: {q['expected_source']}")
        print(f"      Facts matched: {facts_hit}/{facts_total}")
        print(f"      Latency: {result.get('latency_ms', '?')}ms")
        print()
        if source_hit:
            hits += 1

    print(f"  Source-match: {hits}/{len(questions)}")


# ─── CLI (provided — do not modify) ─────────────────────────────────────

def cmd_ingest() -> None:
    print("→ Loading corpus…")
    docs = load_corpus(CORPUS_DIR)
    print(f"  {len(docs)} documents loaded")

    print("→ Chunking…")
    all_chunks: list[dict[str, Any]] = []
    for doc in docs:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"  {doc['source']}: {len(chunks)} chunks")

    print(f"→ Total chunks: {len(all_chunks)}")
    print("→ Setting up Qdrant collection…")
    setup_collection()

    print("→ Ingesting…")
    ingest_chunks(all_chunks)
    print("\n✓ Done. Try: python mp2_rag.py ask")


def cmd_ask() -> None:
    print("Mini-RAG over the Sherlock Holmes corpus.")
    print("Type your question. Empty line or Ctrl-C to exit.\n")
    while True:
        try:
            q = input("? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            return
        result = answer(q, k=3)
        print(f"\n{result['answer']}\n")
        print("  Sources:")
        for c in result["citations"]:
            print(f"    - {c['title']} — {c['section']}")
        print(f"  Latency: {result.get('latency_ms', '?')}ms\n")


def cmd_validate() -> None:
    validate_against(DATA_DIR / "predefined_questions.jsonl")
    learner_path = DATA_DIR / "learner_questions.jsonl"
    if learner_path.exists():
        first = json.loads(learner_path.read_text().splitlines()[0])
        if not first["question"].startswith("Replace this"):
            validate_against(learner_path)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd == "ingest":   cmd_ingest()
    elif cmd == "ask":    cmd_ask()
    elif cmd == "validate": cmd_validate()
    else:
        print(f"Unknown command: {cmd}\n")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()

