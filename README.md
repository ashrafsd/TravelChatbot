# TravelChatbot

Project Structure Overview
TravelChatbot/
│
├── app.py
├── config.py
├── ingest.py
├── rag_pipeline.py
├── requirements.txt
├── tools.py
├── voice_io.py
├── README.md
├── __pycache__/
├── audio_cache/
├── data/
│   └── docs/
│       └── [PDF files]
└── storage/
    └── chroma/
        └── [Chroma DB files]
________________________________________
File Roles and Key Functions
1. app.py
•	Role: Main Streamlit web app. Handles UI, user input (text/voice), conversation state, and orchestrates the chatbot logic.
•	Key Functions/Logic:
o	Sets up Streamlit UI (title, input areas, toggles).
o	Manages session state for conversation history, language, and RAG pipeline.
o	Handles text and voice input (calls stt_whisper_local for speech-to-text).
o	Calls RAGPipeline to retrieve relevant document chunks.
o	Calls answer_query to generate a response.
o	Optionally extracts user info (extract_user_info) and summarizes documents (summarize_document).
o	Handles text-to-speech output (tts).
o	Displays sources and structured outputs.
2. config.py
•	Role: Central configuration for models, API keys, storage paths, and app settings.
•	Key Variables:
o	EMBEDDING_MODEL, OPENAI_API_KEY, COHERE_API_KEY
o	TTS_ENGINE, VECTOR_BACKEND, CHROMA_DIR
o	APP_TITLE
3. ingest.py
•	Role: Data ingestion script. Processes PDF documents, splits them into chunks, embeds them, and stores them in ChromaDB.
•	Key Functions:
o	pdf_to_text: Extracts text from PDF files.
o	build_chunks: Splits text into manageable chunks with metadata.
o	get_embedder: Loads the embedding model.
o	main: Orchestrates the ingestion pipeline (PDF collection, chunking, embedding, upserting into ChromaDB).
4. rag_pipeline.py
•	Role: Implements the Retrieval-Augmented Generation (RAG) pipeline for document search and answer generation.
•	Key Classes/Functions:
o	RAGPipeline: Handles embedding queries, retrieving relevant document chunks, and reranking results.
	embed: Embeds a query.
	retrieve: Retrieves and reranks document chunks.
	build_context: Formats retrieved docs for context.
o	answer_query: Generates a stitched answer from retrieved docs and conversation history (rule-based, can be replaced with LLM).
5. tools.py
•	Role: Utility functions for extracting structured info and summarizing documents.
•	Key Classes/Functions:
o	UserInfo: Pydantic model for user details.
o	extract_user_info: Heuristic extraction of user info from text.
o	SummaryRequest: Pydantic model for summary parameters.
o	summarize_document: Heuristic document summarizer.
6. voice_io.py
•	Role: Handles speech-to-text (STT) and text-to-speech (TTS) operations.
•	Key Functions:
o	stt_whisper_local: Transcribes audio using Whisper CLI.
o	tts: Generates MP3 speech from text using gTTS.
7. requirements.txt
•	Role: Lists all Python dependencies required for the project (Streamlit, ChromaDB, sentence-transformers, gTTS, Whisper, etc.).
8. README.md
•	Role: Documentation for the project (not shown in detail above).
9. audio_cache, docs, chroma
•	Role: Storage directories for audio files, source documents (PDFs), and ChromaDB vector database.
________________________________________
How It All Works Together
•	User interacts via Streamlit UI (app.py), sending text or voice queries.
•	Voice input is transcribed (voice_io.py), text is processed.
•	Query is embedded and relevant document chunks are retrieved (rag_pipeline.py).
•	Answer is generated using retrieved context (answer_query).
•	Optional tools extract structured info (tools.py).
•	Audio output is generated if requested (voice_io.py).
•	Conversation history are displayed.
•	PDFs are ingested and indexed for retrieval (ingest.py).
