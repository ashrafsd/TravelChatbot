import os

# ---- Ollama Falcon 3B model config ----
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "falcon3:3b-instruct-q4_K_M")  # Model name for Ollama API

# ---- Embeddings / LLM backends ----
# Option A (no external key needed): sentence-transformers multilingual-e5
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"

# ---- STT/TTS ----
# Whisper (faster-whisper) for speech-to-text, runs locally
# gTTS for quick TTS, or pyttsx3 for offline
TTS_ENGINE = os.getenv("TTS_ENGINE", "gtts")   # "gtts" or "pyttsx3"

# ---- Vector store ----
# "chroma" (dev simple) or "milvus" (prod). See rag_pipeline.py for Milvus notes.
VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "chroma")
CHROMA_DIR = "storage/chroma"
