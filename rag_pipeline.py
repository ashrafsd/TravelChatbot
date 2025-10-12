import requests
import json
from typing import List, Dict, Tuple
from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer, CrossEncoder
from config import OLLAMA_MODEL, CHROMA_DIR, EMBEDDING_MODEL

def call_ollama(prompt, model=OLLAMA_MODEL, max_tokens=256):
    """Call Ollama Falcon 3B model via local API."""
    url = "http://localhost:11434/api/generate"
    data = {
        "model": model,
        "prompt": prompt,
        "options": {"num_predict": max_tokens}
    }
    response = requests.post(url, json=data, stream=True)
    response.raise_for_status()
    responses = []
    for line in response.iter_lines():
        if line:
            try:
                obj = json.loads(line.decode("utf-8"))
                responses.append(obj.get("response", ""))
            except Exception:
                pass
    return "".join(responses).strip()

def llm_translate(text: str, target_lang: str) -> str:
    """Translate text to target language (either 'en' or 'ar') using Ollama Falcon 3B LLM."""
    if target_lang == "ar":
        prompt = f"Translate the following text to Arabic.\n\nText:\n{text}\n\nArabic translation:"
    else:
        prompt = f"Translate the following text to English.\n\nText:\n{text}\n\nEnglish translation:"
    return call_ollama(prompt, max_tokens=256)


class RAGPipeline:
    """Retrieval-Augmented Generation pipeline using ChromaDB and Ollama Falcon 3B."""
    def __init__(self, k: int = 6):
        """Initialize the RAG pipeline with ChromaDB and embedding models."""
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
        """Embed a query string using the embedding model."""
        return self.embedder.encode([qs], normalize_embeddings=True).tolist()[0]

    def retrieve(self, query: str, k: int = None) -> List[Dict]:
        """Retrieve top-k relevant documents from ChromaDB for the given query."""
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
        """Build a context string from retrieved documents for prompt."""
        blocks = []
        for i, d in enumerate(docs, 1):
            src = d["metadata"].get("source", "")
            blocks.append(f"[{i}] Source: {src}\n{d['text']}\n")
        return "\n---\n".join(blocks)

# Enhanced answer_query using Falcon 7B
def answer_query(query: str, lang: str, history: List[Tuple[str, str]], docs: List[Dict]) -> str:
    # Multilingual support: auto-translate context and query if needed
    context = "\n".join([f"[{i+1}] {d['text']}" for i, d in enumerate(docs)])
    history_str = "\n".join([f"User: {u}\nAssistant: {a}" for u, a in history[-3:]])
    if lang == "ar":
        query_translated = llm_translate(query, "ar")
        context_translated = llm_translate(context, "ar")
    else:
        query_translated = llm_translate(query, "en")
        context_translated = llm_translate(context, "en")

    # Few-shot prompt engineering
    examples = """
Example 1:
User question: What is the refund policy for trip interruption?
Relevant policy excerpts:
[1] Trip interruption refunds are available for covered reasons.
Answer: The refund policy for trip interruption allows refunds for covered reasons. [1]

Example 2:
User question: My name is Ashraf, I'm from Lebanon. I want to go to Turkey for tourism on July 2026.
Relevant policy excerpts:
[1] Travel to Turkey for tourism is allowed in July 2026.
Extracted User Info JSON: {"name": "Ashraf", "nationality": "Lebanese", "destination": "Turkey", "travel_dates": "July 2026", "purpose": "tourism"}

Example 3:
User question: هل يمكنني إلغاء الرحلة واسترداد المال؟
Relevant policy excerpts:
[1] يمكن إلغاء الرحلة واسترداد المال في حالات محددة.
Answer: نعم، يمكنك إلغاء الرحلة واسترداد المال في حالات محددة. [1]
"""

    prompt = f"""
You are a travel policy assistant. Answer clearly and cite sources [#].
{examples}
Conversation history:
{history_str}

Relevant policy excerpts:
{context_translated}

User question: {query_translated}
Answer in {'Arabic' if lang == 'ar' else 'English'}.
"""
    return call_ollama(prompt, max_tokens=256)