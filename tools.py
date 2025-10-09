from pydantic import BaseModel, Field
from typing import Optional, List, Dict

class UserInfo(BaseModel):
    name: Optional[str] = Field(None, description="User full name")
    nationality: Optional[str] = Field(None, description="User nationality")
    destination: Optional[str] = Field(None, description="Intended travel destination")
    travel_dates: Optional[str] = Field(None, description="Dates or range of travel")
    purpose: Optional[str] = Field(None, description="Purpose of travel (tourism, business, etc.)")

def extract_user_info(text: str) -> UserInfo:
    # naive heuristic extractor; replace with an LLM function-call if desired
    ui = UserInfo()
    import re
    m = re.search(r"name\s*[:\-]\s*([A-Za-z\u0600-\u06FF ]+)", text, re.I)
    if m: ui.name = m.group(1).strip()
    m = re.search(r"(?:nationality|جنسية)\s*[:\-]\s*([A-Za-z\u0600-\u06FF ]+)", text, re.I)
    if m: ui.nationality = m.group(1).strip()
    m = re.search(r"(?:destination|الوجهة)\s*[:\-]\s*([A-Za-z\u0600-\u06FF ]+)", text, re.I)
    if m: ui.destination = m.group(1).strip()
    m = re.search(r"(?:dates?|التواريخ)\s*[:\-]\s*([0-9/\-\–A-Za-z\u0600-\u06FF ]+)", text, re.I)
    if m: ui.travel_dates = m.group(1).strip()
    m = re.search(r"(?:purpose|الهدف)\s*[:\-]\s*([A-Za-z\u0600-\u06FF ]+)", text, re.I)
    if m: ui.purpose = m.group(1).strip()
    return ui

class SummaryRequest(BaseModel):
    max_words: int = 150

def summarize_document(text: str, req: SummaryRequest) -> str:
    # simple heuristic summarizer; replace with an LLM for better quality
    words = text.split()
    if len(words) <= req.max_words:
        return text
    return " ".join(words[:req.max_words]) + "…"