import streamlit as st
from rag_pipeline import RAGPipeline, answer_query
from tools import extract_user_info, summarize_document, SummaryRequest
from voice_io import stt_whisper_local
import os
from pathlib import Path
import tempfile

# ---- Automatic tool triggers ----
def should_extract_info(text):
    keywords = ["name", "nationality", "destination", "dates", "purpose", "جنسية", "الوجهة", "التواريخ", "الهدف"]
    return any(k in text.lower() for k in keywords)

def should_summarize(text):
    keywords = ["summarize", "summary", "overview", "brief", "ملخص", "تلخيص"]
    return any(k in text.lower() for k in keywords)
# ---- Session state (conversation memory) ----
if "history" not in st.session_state:
    st.session_state.history = []  # list of (user_text, assistant_text)
if "lang" not in st.session_state:
    st.session_state.lang = "en"   # "en" or "ar"
if "rag" not in st.session_state:
    st.session_state.rag = RAGPipeline(k=6)

st.set_page_config(page_title="Travel Agency Virtual Assistant", page_icon="✈️", layout="centered")
st.title("Travel Agency Virtual Assistant")
# ...existing code...

# ---- Session state (conversation memory) ----
if "history" not in st.session_state:
    st.session_state.history = []  # list of (user_text, assistant_text)
if "lang" not in st.session_state:
    st.session_state.lang = "en"   # "en" or "ar"
if "rag" not in st.session_state:
    st.session_state.rag = RAGPipeline(k=6)

# ---- Input zone: text OR voice ----
st.subheader("Send a message")
text_query = st.text_area(
    "Type here (English or Arabic):",
    height=120,
    placeholder="e.g., What is the refund policy for trip interruption?"
)

# Use streamlit-webrtc for direct recording, fallback to file uploader
audio_file = None
try:
    from streamlit_webrtc import webrtc_streamer, WebRtcMode
    import av
    st.caption("Or record a voice message below. If both are provided, typed text takes priority.")
    webrtc_ctx = webrtc_streamer(
        key="voice_recorder_main",
        mode=WebRtcMode.SENDRECV,  # Pass as string, not enum
        audio_receiver_size=256,
        media_stream_constraints={"audio": True, "video": False},
        async_processing=False,
    )

    # Show recording status and troubleshooting
    if webrtc_ctx.state.playing:
        st.info("Recording... Speak now!")
    else:
        st.markdown("<small>If recording does not start, check your browser permissions or try a different browser.</small>", unsafe_allow_html=True)

    audio_bytes = None
    # Only process audio after recording stops
    if webrtc_ctx.audio_receiver and not webrtc_ctx.state.playing:
        st.info("Recording stopped. Press Send to process your voice message.")
        audio_frames = webrtc_ctx.audio_receiver.get_frames(timeout=1)
        for frame in audio_frames:
            # Convert av.AudioFrame to bytes
            audio_bytes = frame.to_ndarray().tobytes()
            st.session_state.audio_bytes = audio_bytes
            st.audio(audio_bytes, format="audio/wav")
            break
        if not audio_file:
            st.caption("Or upload a voice message (WAV/MP3/M4A). If both are provided, typed text takes priority.")
            audio_file = st.file_uploader("Voice message", type=["wav", "mp3", "m4a"], key="voice_input_main")
except ImportError:
    st.caption("Or upload a voice message (WAV/MP3/M4A). If both are provided, typed text takes priority.")
    audio_file = st.file_uploader("Voice message", type=["wav", "mp3", "m4a"], key="voice_input_main")

# ---- Handle submit ----
if st.button("Send"):
    user_text = (text_query or "").strip()

    # If no text provided, but we have audio -> transcribe using your voice_io.py
    if not user_text:
        temp_audio_path = None
        # If user recorded audio, use session state
        if st.session_state.get("audio_bytes"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tf:
                tf.write(st.session_state.audio_bytes)
                temp_audio_path = tf.name
        # If user uploaded audio
        elif audio_file is not None:
            if hasattr(audio_file, "name") and os.path.exists(audio_file.name):
                temp_audio_path = audio_file.name
            else:
                suffix = Path(audio_file.name).suffix or ".wav"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
                    tf.write(audio_file.read())
                    temp_audio_path = tf.name
        if temp_audio_path:
            st.info("Transcribing your voice message…")
            user_text = stt_whisper_local(temp_audio_path).strip()
            try:
                os.remove(temp_audio_path)
            except Exception:
                pass
            if not user_text:
                st.warning("I couldn't transcribe that audio. Please try again or type your message.")
                st.stop()
            st.success("Transcription complete.")
            st.write("**Transcribed message:**")
            st.write(user_text)

    # Still nothing? bail out.
    if not user_text:
        st.warning("Please type a message or upload a voice note.")
        st.stop()

    # ---- Automatic language detection ----
    try:
        from langdetect import detect
        detected_lang = detect(user_text)
        st.session_state.lang = "ar" if detected_lang == "ar" else "en"
        st.caption(f"Detected language: {'Arabic' if st.session_state.lang == 'ar' else 'English'}")
    except Exception:
        st.session_state.lang = "en"

    # ---- Retrieve & answer ----
    docs = st.session_state.rag.retrieve(user_text)
    reply = answer_query(user_text, st.session_state.lang, st.session_state.history, docs)

    # Optional tools (auto-triggered)
    tool_outputs = []
    if should_extract_info(user_text):
        ui = extract_user_info(user_text)
        tool_outputs.append(("user_info", ui.model_dump()))
        # Show extracted user info JSON in UI
        st.markdown("#### Extracted User Info")
        st.json(ui.model_dump())
    if should_summarize(user_text) and docs:
        s = summarize_document(docs[0]["text"], SummaryRequest(max_words=120))
        tool_outputs.append(("summary", s))

    # Memory
    st.session_state.history.append((user_text, reply))

# ---- Chatbot Conversation (top of page) ----
st.markdown("## Conversation")
for idx, (u, a) in enumerate(st.session_state.history[-10:]):
    with st.container():
        st.markdown(f"<div style='background-color:#e1f5fe; border-radius:10px; padding:8px; margin-bottom:4px;'><b>🧑 User:</b> {u}</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='background-color:#fff3e0; border-radius:10px; padding:8px; margin-bottom:12px;'><b>🤖 Assistant:</b> {a}</div>", unsafe_allow_html=True)

