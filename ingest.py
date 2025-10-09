import os, io, re, yaml, hashlib, time, unicodedata, tempfile, pathlib, requests
from dataclasses import dataclass
from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from chromadb import PersistentClient
from chromadb.utils import embedding_functions
from config import EMBEDDING_MODEL, CHROMA_DIR

DATA_DIR = "data/docs"
os.makedirs(DATA_DIR, exist_ok=True)

def norm(txt: str) -> str:
    return unicodedata.normalize("NFKC", re.sub(r"\s+", " ", txt)).strip()

def download_pdf(url: str) -> str:
    fn = os.path.join(DATA_DIR, hashlib.md5(url.encode()).hexdigest() + ".pdf")
    if not os.path.exists(fn):
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        with open(fn, "wb") as f: f.write(r.content)
    return fn

def pdf_to_text(path: str) -> str:
    # light dep: pypdf
    from pypdf import PdfReader
    reader = PdfReader(path)
    text = []
    for page in reader.pages:
        text.append(page.extract_text() or "")
    return "\n".join(text)

def load_sources() -> List[str]:
    with open("data/sources.yaml", "r") as f:
        y = yaml.safe_load(f)
    return y["pdf_urls"]

def build_chunks(text: str, source: str) -> List[Dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_text(text)
    docs = []
    for i, c in enumerate(chunks):
        docs.append({
            "id": f"{hashlib.md5((source+str(i)).encode()).hexdigest()}",
            "text": norm(c),
            "metadata": {"source": source, "chunk": i}
        })
    return docs

def get_embedder():
    # Local multilingual embedder (works for English & Arabic)
    model = SentenceTransformer(EMBEDDING_MODEL)
    def _embed(texts: List[str]):
        return model.encode(texts, normalize_embeddings=True).tolist()
    return _embed

def main():
    urls = load_sources()
    all_docs = []
    for u in urls:
        path = download_pdf(u)
        txt = pdf_to_text(path)
        docs = build_chunks(txt, u)
        all_docs.extend(docs)

    client = PersistentClient(CHROMA_DIR)
    if "travel_policies" in [c.name for c in client.list_collections()]:
        client.delete_collection("travel_policies")
    coll = client.create_collection(
        name="travel_policies",
        metadata={"hnsw:space": "cosine"},
        embedding_function=None  # we'll pass embeddings explicitly
    )

    embed = get_embedder()
    ids = [d["id"] for d in all_docs]
    texts = [d["text"] for d in all_docs]
    metas = [d["metadata"] for d in all_docs]
    embs = embed(texts)
    coll.add(ids=ids, documents=texts, embeddings=embs, metadatas=metas)
    print(f"Ingested {len(all_docs)} chunks.")

if __name__ == "__main__":
    main()