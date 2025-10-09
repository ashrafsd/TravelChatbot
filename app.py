# app.py
import streamlit as st
from rag_pipeline import RAGPipeline, answer_query
from tools import extract_user_info, summarize_document, SummaryRequest
from voice_io import stt_whisper_local, tts
import os
from pathlib import Path
import base64
import tempfile

st.set_page_config(page_title="Travel Agency Virtual Assistant", page_icon="✈️", layout="centered")
st.title("Travel Agency Virtual Assistant")

# ---- Session state (conversation memory) ----
if "history" not in st.session_state:
    st.session_state.history = []  # list of (user_text, assistant_text)
if "lang" not in st.session_state:
    st.session_state.lang = "en"   # "en" or "ar"
if "rag" not in st.session_state:
    st.session_state.rag = RAGPipeline(k=6)

# ---- Language + voice output toggle ----
c1, c2 = st.columns(2)
with c1:
    st.session_state.lang = st.radio("Language / اللغة", ["en", "ar"], index=0)
with c2:
    speak_out = st.checkbox("Read the answer out loud", value=False)

# ---- Input zone: text OR voice ----
st.subheader("Send a message")
text_query = st.text_area(
    "Type here (English or Arabic):",
    height=120,
    placeholder="e.g., What is the refund policy for trip interruption?"
)

st.caption("Or upload a voice message (WAV/MP3/M4A). If both are provided, typed text takes priority.")
audio_file = st.file_uploader("Voice message", type=["wav", "mp3", "m4a"])

# ---- Optional structured tools ----
tc1, tc2, tc3 = st.columns(3)
with tc1:
    do_extract = st.checkbox("Extract user info")
with tc2:
    do_summary = st.checkbox("Summarize top doc")
with tc3:
    show_sources = st.checkbox("Show sources", value=True)

# ---- Handle submit ----
if st.button("Send"):
    user_text = (text_query or "").strip()

    # If no text provided, but we have audio -> transcribe using your voice_io.py
    if not user_text and audio_file is not None:
        # Save uploaded audio to a temp file path for whisper CLI
        suffix = Path(audio_file.name).suffix or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
            tf.write(audio_file.read())
            temp_audio_path = tf.name

        # NOTE: your stt_whisper_local() currently uses --language ar
        # If you want auto-detect or English, adapt the function in voice_io.py.
        st.info("Transcribing your voice message…")
        user_text = stt_whisper_local(temp_audio_path).strip()

        # Clean up temp file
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

    # ---- Retrieve & answer ----
    docs = st.session_state.rag.retrieve(user_text)
    reply = answer_query(user_text, st.session_state.lang, st.session_state.history, docs)

    # Optional tools
    tool_outputs = []
    if do_extract:
        ui = extract_user_info(user_text)
        tool_outputs.append(("user_info", ui.model_dump()))
    if do_summary and docs:
        s = summarize_document(docs[0]["text"], SummaryRequest(max_words=120))
        tool_outputs.append(("summary", s))

    # Memory
    st.session_state.history.append((user_text, reply))

    # Show assistant reply
    st.subheader("Assistant")
    st.write(reply)

    # TTS (gTTS) with your voice_io.py
    if speak_out:
        out_lang = "ar" if st.session_state.lang == "ar" else "en"
        mp3_path = tts(reply, lang=out_lang)
        try:
            with open(mp3_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            st.audio(f"data:audio/mp3;base64,{b64}", format="audio/mp3")
            st.caption("Spoken response")
        finally:
            # optional: keep cache if you like; here we try to remove temp file
            try:
                os.remove(mp3_path)
            except Exception:
                pass

    # Sources
    if show_sources and docs:
        st.markdown("#### Sources")
        for i, d in enumerate(docs, 1):
            src = d["metadata"].get("source", "")
            ch = d["metadata"].get("chunk", "")
            st.write(f"[{i}] {src} (chunk {ch})")

    # Structured outputs
    if tool_outputs:
        st.markdown("#### Structured outputs")
        for name, payload in tool_outputs:
            st.json({name: payload})

# ---- Conversation history (last 10) ----
with st.expander("Conversation history"):
    for u, a in st.session_state.history[-10:]:
        st.markdown(f"**User:** {u}")
        st.markdown(f"**Assistant:** {a}")
