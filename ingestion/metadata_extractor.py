import re
import os

CLAUSE_KEYWORDS = {
    "indemnification": ["indemnif", "hold harmless", "defend"],
    "termination": ["terminat", "cancel", "expir"],
    "payment": ["payment", "invoice", "fee", "compensation", "remuneration"],
    "confidentiality": ["confidential", "non-disclosure", "proprietary"],
    "governing_law": ["governing law", "jurisdiction", "venue"],
    "intellectual_property": ["intellectual property", "ownership", "copyright", "patent"],
    "limitation_of_liability": ["limitation of liability", "liable", "cap on damages"],
    "warranty": ["warrant", "represent", "guarantee"],
    "definitions": ["means ", "shall mean", "defined as"],
    "assignment": ["assign", "transfer", "delegate"],
}

def classify_clause(text: str) -> str:
    text_lower = text.lower()
    for clause_type, keywords in CLAUSE_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            return clause_type
    return "general"

def estimate_page_number(chunk_index: int, chunks_per_page: int = 3) -> int:
    return (chunk_index // chunks_per_page) + 1

def extract_metadata(chunk: dict, document_name: str) -> dict:
    return {
        "document_name": os.path.basename(document_name),
        "section_title": chunk.get("section_title", ""),
        "page_number": estimate_page_number(chunk["chunk_index"]),
        "clause_type": classify_clause(chunk["text"]),
        "chunk_index": chunk["chunk_index"],
    }

def attach_metadata(chunks: list[dict], document_path: str) -> list[dict]:
    enriched = []
    for chunk in chunks:
        metadata = extract_metadata(chunk, document_path)
        enriched.append({**chunk, **metadata})
    return enriched