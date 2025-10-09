import io, tempfile, os
from typing import Optional
from gtts import gTTS
import uuid

def stt_whisper_local(wav_bytes: bytes) -> str:
    # Use faster-whisper (local) to transcribe
    # Expect 16kHz mono WAV from streamlit-webrtc
    import soundfile as sf
    import numpy as np
    from faster_whisper import WhisperModel

    model_size = os.getenv("WHISPER_MODEL_SIZE", "base")
    model = WhisperModel(model_size, compute_type="int8")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(wav_bytes)
        temp = f.name
    segments, _ = model.transcribe(temp, vad_filter=True)
    text = " ".join([s.text for s in segments]).strip()
    os.remove(temp)
    return text

def tts(text: str, lang_code: str = "en") -> str:
    # Returns path to generated mp3
    fn = f"/tmp/{uuid.uuid4().hex}.mp3"
    gTTS(text=text, lang=("ar" if lang_code=="ar" else "en")).save(fn)
    return fn