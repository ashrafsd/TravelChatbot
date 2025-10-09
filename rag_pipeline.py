from typing import List, Dict, Tuple
from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer, CrossEncoder
import os
from config import CHROMA_DIR, COHERE_API_KEY, EMBEDDING_MODEL

class RAGPipeline:
    def __init__(self, k: int = 6):
        self.client = PersistentClient(CHROMA_DIR)
        self.coll = self.client.get_collection("travel_policies")
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        # Cross-encoder reranker (multilingual) as an alternative to Cohere
        try:
            self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        except Exception:
            self.reranker = None
        self.k = k

    def embed(self, qs: str):
        return self.embedder.encode([qs], normalize_embeddings=True).tolist()[0]

    def retrieve(self, query: str, k: int = None) -> List[Dict]:
        k = k or self.k
        qv = self.embed(query)
        res = self.coll.query(query_embeddings=[qv], n_results=k*2)
        docs = [
            {"text": d, "metadata": m, "dist": dist}
            for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]
        # optional rerank
        if self.reranker:
            pairs = [(query, d["text"]) for d in docs]
            scores = self.reranker.predict(pairs)
            for d, s in zip(docs, scores):
                d["score"] = float(s)
            docs = sorted(docs, key=lambda x: x.get("score", 0), reverse=True)[:k]
        else:
            docs = docs[:k]
        return docs

    def build_context(self, query: str, docs: List[Dict]) -> str:
        blocks = []
        for i, d in enumerate(docs, 1):
            src = d["metadata"].get("source", "")
            blocks.append(f"[{i}] Source: {src}\n{d['text']}\n")
        return "\n---\n".join(blocks)

def answer_query(query: str, lang: str, history: List[Tuple[str, str]], docs: List[Dict]) -> str:
    # Simple prompt template; swap in your favorite LLM (OpenAI, GPT-4o-mini, etc.)
    # Here we keep it model-agnostic and produce a rule-based stitched answer.
    import textwrap
    header_en = "You are a travel policy assistant. Answer clearly and cite sources [#]."
    header_ar = "أنت مساعد لسياسات السفر. أجب بوضوح واستشهد بالمراجع [#]."
    header = header_ar if lang == "ar" else header_en

    key_points = []
    for idx, d in enumerate(docs, 1):
        snippet = d["text"]
        # Take a short extract per doc
        snippet = " ".join(snippet.split()[:80])
        key_points.append(f"[{idx}] {snippet}")

    preface = "Previous conversation:\n" + "\n".join([f"User: {u}\nAssistant: {a}" for u, a in history[-3:]]) if history else ""
    body = "\n".join(key_points)
    answer = f"{header}\n\n{preface}\n\nTop relevant policy excerpts:\n{body}\n\nDraft an answer in {('Arabic' if lang=='ar' else 'English')} using these excerpts."
    # For now we return the stitched outline. If you plug an LLM, pass (system, user) with body as context.
    return textwrap.dedent(answer).strip()