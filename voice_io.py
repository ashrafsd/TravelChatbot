import os
import uuid
from gtts import gTTS
from pathlib import Path
import subprocess

AUDIO_DIR = Path("audio_cache")
AUDIO_DIR.mkdir(exist_ok=True)
def _tmp(name: str, ext: str) -> str:
    return str(AUDIO_DIR / f"{name}_{uuid.uuid4().hex}.{ext}")

def stt_whisper_local(audio_path: str) -> str:
    """
    Replace this with your actual Whisper call.
    Example below uses the 'whisper' CLI if installed.
    """
    try:
        # If you installed openai-whisper, this CLI is available.
        # Or call the Python API instead.
        result_txt = _tmp("transcript", "txt")
        subprocess.run(
            ["whisper", audio_path, "--language", "ar", "--task", "transcribe", "--output_format", "txt", "--output_dir", AUDIO_DIR],
            check=True
        )
        # whisper CLI writes <basename>.txt next to file; find it:
        base = Path(audio_path).with_suffix("").name
        txt_file = AUDIO_DIR / f"{base}.txt"
        if txt_file.exists():
            return txt_file.read_text(encoding="utf-8").strip()
        return ""
    except Exception:
        # Minimal fallback: return empty, your app can handle gracefully
        return ""

def tts(text: str, lang: str = "en") -> str:
    """
    gTTS-based TTS. Returns path to the generated MP3 file.
    """
    out_path = _tmp("tts", "mp3")
    tts = gTTS(text=text, lang=lang)
    tts.save(out_path)
    return out_path