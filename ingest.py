import os, re, hashlib, unicodedata, glob
from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from chromadb import PersistentClient
from config import EMBEDDING_MODEL, CHROMA_DIR
import requests
from config import OLLAMA_MODEL
import json

DATA_DIR = "data/docs"
os.makedirs(DATA_DIR, exist_ok=True)

def norm(txt: str) -> str:
    """Normalize whitespace and unicode in text."""
    return unicodedata.normalize("NFKC", re.sub(r"\s+", " ", txt)).strip()

def pdf_to_text(path: str) -> str:
    """Extract text from a PDF file."""
    from pypdf import PdfReader
    reader = PdfReader(path)
    text = []
    for page in reader.pages:
        text.append(page.extract_text() or "")
    return "\n".join(text)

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

def llm_chunk_summary(chunk: str) -> str:
    """Summarize a text chunk using Ollama Falcon 3B LLM."""
    prompt = f"Summarize the following document chunk in 40 words or less.\n\nChunk:\n{chunk}\n\nSummary:"
    summary = call_ollama(prompt, max_tokens=60)
    return summary.strip()

def llm_doc_classification(text: str) -> str:
    """Classify the type of travel document using Ollama Falcon 3B LLM."""
    prompt = f"Classify the type of travel document (e.g., insurance policy, booking conditions, trip cancellation, etc.) for the following text.\n\nText:\n{text}\n\nType:"
    doc_type = call_ollama(prompt, max_tokens=20)
    return doc_type.strip()

def build_chunks(text: str, source: str) -> List[Dict]:
    """Split text into chunks, summarize each, and prepare for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_text(text)
    doc_type = llm_doc_classification(text)
    docs = []
    for i, c in enumerate(chunks):
        summary = llm_chunk_summary(c)
        docs.append({
            "id": f"{hashlib.md5((source+str(i)).encode()).hexdigest()}",
            "text": norm(c),
            "metadata": {"source": source, "chunk": i, "summary": summary, "doc_type": doc_type}
        })
    return docs

def get_embedder():
    """Initialize and return the embedding model."""
    model = SentenceTransformer(EMBEDDING_MODEL)
    def _embed(texts: List[str]):
        return model.encode(texts, normalize_embeddings=True).tolist()
    return _embed

def main():
    """Ingest local PDFs into ChromaDB with embeddings and metadata."""
    # 1) Collect local PDFs
    pdf_paths = sorted(glob.glob(os.path.join(DATA_DIR, "*.pdf")))
    if not pdf_paths:
        raise SystemExit(f"No PDFs found in {DATA_DIR}. Please add some files in this directory and rerun.")

    # 2) Parse & chunk
    all_docs = []
    for path in pdf_paths:
        txt = pdf_to_text(path)
        source_label = os.path.basename(path)
        docs = build_chunks(txt, source_label)
        all_docs.extend(docs)

    # 3) Create / reset Chroma collection
    client = PersistentClient(CHROMA_DIR)
    if "travel_policies" in [c.name for c in client.list_collections()]:
        client.delete_collection("travel_policies")
    coll = client.create_collection(
        name="travel_policies",
        metadata={"hnsw:space": "cosine"},
        embedding_function=None
    )

    # 4) Embed & upsert
    embed = get_embedder()
    ids = [d["id"] for d in all_docs]
    texts = [d["text"] for d in all_docs]
    metas = [d["metadata"] for d in all_docs]
    embs = embed(texts)

    coll.add(ids=ids, documents=texts, embeddings=embs, metadatas=metas)
    print(f"Ingested {len(all_docs)} chunks from {len(pdf_paths)} local PDFs.")

if __name__ == "__main__":
    main()
