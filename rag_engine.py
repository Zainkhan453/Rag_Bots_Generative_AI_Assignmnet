"""Runtime implementation of the two evaluated RAG workflows.

Author: Zain Khan
Student ID: F2023266844
Section: V4
"""

import hashlib
import json
import re
from pathlib import Path
from threading import RLock
from uuid import uuid4

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
QA_MODEL = "deepset/minilm-uncased-squad2"
GEN_MODEL = "google/flan-t5-small"
CHUNK_SIZE = 180
OVERLAP = 30
TOP_K = 3
MIN_CONFIDENCE = 0.30
FALLBACK = "I couldn't find enough information in the indexed sources to answer that."
HANDBOOK_TITLE = "UMT Undergraduate Participants’ Handbook, 2025–2026"
HANDBOOK_URL = "https://admin.umt.edu.pk/Media/Site/UMT/SubSites/ORG/FileManager/2026/Jan/Handbook%20Undergraduate%20Studies%202025-26%20150126.pdf"
HANDBOOK_SHA256 = "bb541cfb8a1dcce75c2bb2f1f7f2dfd994405f301acea0135a815315739c7253"
JAZZ_QUESTIONS = [
    ("How long does Weekly Super Max last?", "weekly-super-max", ("*506#", "7 calendar days")),
    ("What is the minimum and maximum balance I can share through Jazz Share?", "jazz-share", ("rs. 15", "rs. 500")),
    ("What validity periods can I choose for a custom Jazz bundle?", "make-your-own-bundle", ("*303#", "1,7 & 30 days")),
]
HANDBOOK_QUESTIONS = [
    "What minimum percentage of attendance is required to be eligible for the final examination?",
    "Who must approve adding or dropping a course?",
    "What is the maximum period a participant may freeze a semester?",
]


def word_windows(text):
    words = text.split()
    for start in range(0, len(words), CHUNK_SIZE - OVERLAP):
        end = start + CHUNK_SIZE
        yield " ".join(words[start:end])
        if end >= len(words):
            break


def heading_sections(blocks):
    section = []
    has_body = False
    for block in blocks:
        is_heading = block["tag"] in ("h1", "h2", "h3", "h4", "h5", "h6")
        if is_heading and has_body:
            yield " ".join(section)
            section = []
            has_body = False
        section.append(block["text"])
        if not is_heading:
            has_body = True
    if has_body:
        yield " ".join(section)


def load_jazz_chunks():
    pages = json.loads((ROOT / "jazz_snapshot.json").read_text(encoding="utf-8"))["pages"]
    chunks = {"fixed": [], "heading": []}
    for page_id, page in pages.items():
        blocks = page["blocks"]
        passages = {
            "fixed": word_windows(" ".join(block["text"] for block in blocks)),
            "heading": (passage for section in heading_sections(blocks) for passage in word_windows(section)),
        }
        for method, texts in passages.items():
            for number, passage in enumerate(texts, 1):
                chunks[method].append({
                    "chunk_id": f"{page_id}-{method}-{number:03d}",
                    "text": passage,
                    "url": page["url"],
                    "accessed_on": page["accessed_on"],
                })
    return chunks


def load_handbook_chunks():
    path = ROOT / "umt_handbook_2025-26.pdf"
    if hashlib.sha256(path.read_bytes()).hexdigest() != HANDBOOK_SHA256:
        raise ValueError("The handbook does not match the evaluated 2025–2026 edition.")
    chunks = []
    for page_number, page in enumerate(PdfReader(path).pages, 1):
        if 3 <= page_number <= 6:
            continue
        text = page.extract_text() or ""
        text = re.sub(r"P\s*a\s*r\s*t\s*i\s*c\s*i\s*p\s*a\s*n\s*t\s*s[’']?\s*H\s*a\s*n\s*d\s*b\s*o\s*o\s*k", "", text, flags=re.I)
        text = re.sub(r"(?m)^\s*Page\s+\d+\s*$", "", text)
        for number, passage in enumerate(word_windows(" ".join(text.split())), 1):
            chunks.append({
                "chunk_id": f"umt-p{page_number:03d}-{number:02d}",
                "title": HANDBOOK_TITLE,
                "pdf_page": page_number,
                "printed_page": str(page_number - 7) if page_number >= 8 else "front matter",
                "url": HANDBOOK_URL,
                "text": passage,
            })
    return chunks


def normalize(text):
    return " ".join(text.split()).casefold().strip(" .!?,\"'")


class RagEngine:
    def __init__(self):
        import chromadb
        from fastembed import TextEmbedding
        from qdrant_client import QdrantClient, models

        self.lock = RLock()
        self.embedder = TextEmbedding(model_name=MODEL_NAME, threads=2)
        self.chroma = chromadb.EphemeralClient()
        self.qdrant = QdrantClient(":memory:")
        self.collections = {}
        self.qdrant_names = {}
        self.qa = None
        self.generator = None
        run_id = uuid4().hex[:8]
        jazz_chunks = load_jazz_chunks()
        self.counts = {method: len(chunks) for method, chunks in jazz_chunks.items()}
        for method, chunks in jazz_chunks.items():
            vectors = self.embed([c["text"] for c in chunks])
            name = f"jazz-{method}-{run_id}"
            self.collections[method] = self.add_chroma(name, chunks, vectors)
            self.qdrant.create_collection(name, vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE))
            self.qdrant.upsert(name, points=[models.PointStruct(id=i, vector=v, payload=c) for i, (v, c) in enumerate(zip(vectors, chunks))], wait=True)
            self.qdrant_names[method] = name
            assert self.qdrant.count(name, exact=True).count == len(chunks)
        chunks = load_handbook_chunks()
        self.counts["handbook"] = len(chunks)
        self.collections["handbook"] = self.add_chroma(f"umt-handbook-{run_id}", chunks, self.embed([c["text"] for c in chunks]))

    def embed(self, texts):
        return [vector.tolist() for vector in self.embedder.embed(texts, batch_size=16)]

    def add_chroma(self, name, chunks, vectors):
        collection = self.chroma.create_collection(name, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)
        collection.add(ids=[c["chunk_id"] for c in chunks], embeddings=vectors, documents=[c["text"] for c in chunks],
                       metadatas=[{k: v for k, v in c.items() if k not in ("text", "chunk_id")} for c in chunks])
        assert collection.count() == len(chunks)
        return collection

    def retrieve(self, method, database, vector):
        if database == "Chroma":
            collection = self.collections[method]
            result = collection.query(query_embeddings=[vector], n_results=min(TOP_K, collection.count()), include=["documents", "metadatas"])
            return [{"chunk_id": cid, "text": text, **meta} for cid, text, meta in zip(result["ids"][0], result["documents"][0], result["metadatas"][0])]
        points = self.qdrant.query_points(collection_name=self.qdrant_names[method], query=vector, limit=TOP_K, with_payload=True).points
        return [point.payload for point in points]

    def evaluate(self):
        rows = []
        with self.lock:
            vectors = self.embed([q[0] for q in JAZZ_QUESTIONS])
            for method in ("fixed", "heading"):
                for database in ("Chroma", "Qdrant"):
                    ranks = []
                    for (_, page_id, terms), vector in zip(JAZZ_QUESTIONS, vectors):
                        results = self.retrieve(method, database, vector)
                        rank = next((i for i, c in enumerate(results, 1) if c["chunk_id"].startswith(page_id + "-") and all(t in c["text"].casefold() for t in terms)), None)
                        ranks.append(rank)
                    rows.append({"Chunking": method.title(), "Database": database, "Chunks": self.counts[method], "Hit@3": f"{sum(rank is not None for rank in ranks)}/3", **{f"Q{i + 1} rank": rank for i, rank in enumerate(ranks)}})
        return rows

    def answer(self, question, method="fixed", database="Chroma"):
        with self.lock:
            if self.qa is None or self.generator is None:
                from transformers import pipeline
                import torch

                torch.set_num_threads(2)
                if self.qa is None:
                    self.qa = pipeline("question-answering", model=QA_MODEL, device=-1)
                if self.generator is None:
                    self.generator = pipeline("text2text-generation", model=GEN_MODEL, device=-1)
            retrieved = self.retrieve(method, database, self.embed([question])[0])
            for rank, chunk in enumerate(retrieved, 1):
                pred = self.qa(question=question, context=chunk["text"], handle_impossible_answer=True, max_answer_len=50)
                span = pred["answer"].strip()
                if not span or pred["score"] < MIN_CONFIDENCE or normalize(span) not in normalize(chunk["text"]):
                    continue
                start, end = pred["start"], pred["end"]
                evidence = chunk["text"][max(0, start - 90):min(len(chunk["text"]), end + 130)].strip()
                prompt = f"Answer the question with the short answer from the passage.\nQuestion: {question}\nPassage: {evidence}\nShort answer:"
                generated = self.generator(prompt, max_new_tokens=45, do_sample=False)[0]["generated_text"].strip()
                valid = normalize(generated) == normalize(span)
                return {"answer": generated if valid else span, "source": chunk, "evidence": evidence, "confidence": float(pred["score"]), "rank": rank, "mode": "Generated and validated" if valid else "Verified extractive span", "retrieved": retrieved}
        return {"answer": FALLBACK, "source": None, "retrieved": retrieved}
