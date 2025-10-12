import uuid
from gtts import gTTS
from pathlib import Path
import subprocess
import requests
from config import OLLAMA_MODEL

AUDIO_DIR = Path("audio_cache")
AUDIO_DIR.mkdir(exist_ok=True)
def _tmp(name: str, ext: str) -> str:
    """Generate a unique temp file path in AUDIO_DIR."""
    return str(AUDIO_DIR / f"{name}_{uuid.uuid4().hex}.{ext}")

def call_ollama(prompt, model=OLLAMA_MODEL, max_tokens=80):
    """Call Ollama Falcon 3B model via local API."""
    import json
    url = "http://localhost:11434/api/generate"
    data = {
        "model": model,
        "prompt": prompt,
        "options": {"num_predict": max_tokens}
    }
    response = requests.post(url, json=data, stream=True)
    response.raise_for_status()
    responses = []
    for line in response.iter_lines():
        if line:
            try:
                obj = json.loads(line.decode("utf-8"))
                responses.append(obj.get("response", ""))
            except Exception:
                pass
    return "".join(responses).strip()


def stt_whisper_local(audio_path: str) -> str:
    """
    Transcribe audio and clean/paraphrase using Ollama Falcon 3B LLM.
    """
    try:
        result_txt = _tmp("transcript", "txt")
        subprocess.run(
            ["whisper", audio_path, "--language", "ar", "--task", "transcribe", "--output_format", "txt", "--output_dir", AUDIO_DIR],
            check=True
        )
        base = Path(audio_path).with_suffix("").name
        txt_file = AUDIO_DIR / f"{base}.txt"
        if txt_file.exists():
            raw_text = txt_file.read_text(encoding="utf-8").strip()
            # Clean/paraphrase with Ollama Falcon 3B LLM
            prompt = f"Clean and paraphrase the following transcribed text for clarity.\n\nText:\n{raw_text}\n\nCleaned text:"
            cleaned = call_ollama(prompt, max_tokens=80)
            return cleaned
        return ""
    except Exception:
        return ""

def tts(text: str, lang: str = "en") -> str:
    """
    gTTS-based TTS. Returns path to the generated MP3 file.
    """
    out_path = _tmp("tts", "mp3")
    tts = gTTS(text=text, lang=lang)
    tts.save(out_path)
    return out_path