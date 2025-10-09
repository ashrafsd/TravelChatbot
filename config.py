import os

# ---- Embeddings / LLM backends ----
# Option A (no external key needed): sentence-transformers multilingual-e5
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
# Optionally, set OPENAI_API_KEY to use OpenAI text-embedding-3-large for higher quality
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# ---- Optional reranker (Cohere) ----
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")

# ---- STT/TTS ----
# Whisper (faster-whisper) for speech-to-text, runs locally
# gTTS for quick TTS, or pyttsx3 for offline
TTS_ENGINE = os.getenv("TTS_ENGINE", "gtts")   # "gtts" or "pyttsx3"

# ---- Vector store ----
# "chroma" (dev simple) or "milvus" (prod). See rag_pipeline.py for Milvus notes.
VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "chroma")
CHROMA_DIR = "storage/chroma"

# App
APP_TITLE = "Travel Agency Virtual Assistant"