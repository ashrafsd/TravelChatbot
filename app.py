import streamlit as st
from rag_pipeline import RAGPipeline, answer_query
from tools import extract_user_info, summarize_document, SummaryRequest
from voice_io import stt_whisper_local, tts
from config import APP_TITLE
from io import BytesIO
import base64

st.set_page_config(page_title=APP_TITLE, page_icon="✈️", layout="centered")
st.title(APP_TITLE)

# Session state (memory)
if "history" not in st.session_state: st.session_state.history = []  # list[(user, assistant)]
if "lang" not in st.session_state: st.session_state.lang = "en"      # "en" or "ar"
if "rag" not in st.session_state: st.session_state.rag = RAGPipeline(k=6)

col1, col2 = st.columns(2)
with col1:
    st.session_state.lang = st.radio("Language / اللغة", ["en", "ar"], index=0)
with col2:
    st.write("Voice mode: record below")

# Voice recorder (requires streamlit-webrtc; fallback: file_uploader)
try:
    from streamlit_webrtc import webrtc_streamer, WebRtcMode
    ctx = webrtc_streamer(key="speech", mode=WebRtcMode.SENDRECV, audio_receiver_size=1024, media_stream_constraints={"audio": True, "video": False})
    st.caption("Click Start, speak, then Stop. Hit 'Transcribe' to use it.")
    if ctx and ctx.audio_receiver:
        if st.button("Transcribe"):
            audio_frames = ctx.audio_receiver.get_frames(timeout=2)
            wav_bytes = b"".join([f.to_ndarray().tobytes() for f in audio_frames])  # minimal; you may convert properly to WAV
            # For a robust WAV, consider pydub or soundfile formatting
            st.warning("Using a minimal audio capture; for production wrap to a proper WAV.")
            query = stt_whisper_local(wav_bytes)
            st.session_state["stt_text"] = query
            st.success("Transcribed.")
except Exception:
    st.info("Install streamlit-webrtc for live voice. Otherwise, upload a WAV/MP3 below.")
    up = st.file_uploader("Upload audio", type=["wav","mp3"])
    if up and st.button("Transcribe"):
        query = stt_whisper_local(up.read())
        st.session_state["stt_text"] = query
        st.success("Transcribed.")

# Text box with any transcribed content prefilled
prefill = st.session_state.get("stt_text", "")
query = st.text_area("Your question (English or Arabic):", value=prefill, height=120, placeholder="e.g., What is the refund policy for trip interruption?")
tools_col = st.columns(3)
with tools_col[0]:
    do_extract = st.checkbox("Extract user info")
with tools_col[1]:
    do_summary = st.checkbox("Summarize top doc")
with tools_col[2]:
    do_voice = st.checkbox("Read answer out loud")

if st.button("Ask"):
    lang = st.session_state.lang
    docs = st.session_state.rag.retrieve(query)
    reply = answer_query(query, lang, st.session_state.history, docs)

    # (Optional) tools
    tool_outputs = []
    if do_extract:
        ui = extract_user_info(query)
        tool_outputs.append(("user_info", ui.model_dump()))
    if do_summary and docs:
        s = summarize_document(docs[0]["text"], SummaryRequest(max_words=120))
        tool_outputs.append(("summary", s))

    st.session_state.history.append((query, reply))
    st.markdown("### Assistant")
    st.write(reply)
    if tool_outputs:
        st.markdown("#### Structured outputs")
        for name, payload in tool_outputs:
            st.json({name: payload})

    # Show sources
    st.markdown("#### Sources")
    for i, d in enumerate(docs, 1):
        st.write(f"[{i}] {d['metadata'].get('source','')} (chunk {d['metadata'].get('chunk')})")

    # TTS
    if do_voice:
        mp3_path = tts(reply, lang_code=lang)
        with open(mp3_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        st.audio(f"data:audio/mp3;base64,{b64}", format="audio/mp3")
        st.caption("Spoken response")

# History
with st.expander("Conversation history"):
    for u, a in st.session_state.history[-10:]:
        st.markdown(f"**User:** {u}")
        st.markdown(f"**Assistant:** {a}")