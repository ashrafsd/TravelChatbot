from pydantic import BaseModel, Field
from typing import Optional

# Ollama Falcon 3B inference utility
import json, re
import requests
from config import OLLAMA_MODEL
import json

class UserInfo(BaseModel):
    """Schema for extracted user information."""
    name: Optional[str] = Field(None, description="User full name")
    nationality: Optional[str] = Field(None, description="User nationality")
    destination: Optional[str] = Field(None, description="Intended travel destination")
    travel_dates: Optional[str] = Field(None, description="Dates or range of travel")
    purpose: Optional[str] = Field(None, description="Purpose of travel (tourism, business, etc.)")

def call_ollama(prompt, model=OLLAMA_MODEL, max_tokens=256):
    """Call Ollama Falcon 3B model via local API."""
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

def extract_user_info(text: str) -> UserInfo:
    """Extract user information from text using Ollama Falcon 3B LLM."""
    # Few-shot classification: should we extract?
    classify_examples = [
        ("My name is Ashraf, I'm from Lebanon. I want to go to Turkey for tourism on July 2026.", "extract"),
        ("What is the refund policy for trip interruption?", "text"),
        ("I want to visit Paris in December.", "extract"),
        ("Tell me about travel insurance.", "text"),
    ]
    classify_prompt = "Decide if the following text should be extracted as a JSON object (extract) or answered as normal text (text).\n"
    for ex, label in classify_examples:
        classify_prompt += f"Text: {ex}\nType: {label}\n"
    classify_prompt += f"Text: {text}\nType:"
    classify_result = call_ollama(classify_prompt, max_tokens=8)
    print("[extract_user_info] LLM classify output:", classify_result)
    if isinstance(classify_result, str) and "extract" in classify_result.lower():
        # Few-shot example for better extraction
        example_text = "My name is Ashraf, I'm from Lebanon. I want to go to Turkey for tourism on July 2026."
        example_json = '{"name": "Ashraf", "nationality": "Lebanese", "destination": "Turkey", "travel_dates": "July 2026", "purpose": "tourism"}'
        prompt = (
            "Extract the following user information from the text. "
            "Return ONLY a JSON object with keys: name, nationality, destination, travel_dates, purpose. Do not include any explanation, commentary, or extra text. "
            f"\nExample:\nText: {example_text}\nUserInfo: {example_json}\n" 
            f"Text: {text}\nUserInfo:"
        )
    result = call_ollama(prompt, max_tokens=128)
    print("[extract_user_info] LLM raw output:", result)
    if not isinstance(result, str):
        result = str(result)
    match = re.search(r'\{.*\}', result, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            return UserInfo(**data)
        except Exception:
            print("[extract_user_info] JSON decode error:", match.group(0))
            pass
    return UserInfo()

class SummaryRequest(BaseModel):
    max_words: int = 150

# Ollama-based document summarization
def summarize_document(text: str, req: SummaryRequest) -> str:
    """Summarize a document using Ollama Falcon 3B LLM."""
    prompt = f"Summarize the following document in {req.max_words} words or less.\n\nDocument:\n{text}\n\nSummary:"
    summary = call_ollama(prompt, max_tokens=req.max_words + 20)
    return summary.strip()