import os, re, hashlib, unicodedata, glob
from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from chromadb import PersistentClient
from config import EMBEDDING_MODEL, CHROMA_DIR

DATA_DIR = "data/docs"
os.makedirs(DATA_DIR, exist_ok=True)

def norm(txt: str) -> str:
    return unicodedata.normalize("NFKC", re.sub(r"\s+", " ", txt)).strip()

def pdf_to_text(path: str) -> str:
    from pypdf import PdfReader
    reader = PdfReader(path)
    text = []
    for page in reader.pages:
        text.append(page.extract_text() or "")
    return "\n".join(text)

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
    model = SentenceTransformer(EMBEDDING_MODEL)
    def _embed(texts: List[str]):
        return model.encode(texts, normalize_embeddings=True).tolist()
    return _embed

def main():
    # 1) Collect local PDFs
    pdf_paths = sorted(glob.glob(os.path.join(DATA_DIR, "*.pdf")))
    if not pdf_paths:
        raise SystemExit(f"No PDFs found in {DATA_DIR}. Put your files there and rerun.")

    # 2) Parse & chunk
    all_docs = []
    for path in pdf_paths:
        txt = pdf_to_text(path)
        source_label = os.path.basename(path)  # keep just the filename as source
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
