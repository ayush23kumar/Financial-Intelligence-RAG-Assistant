from dataclasses import dataclass
from typing import List
import os
import requests
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    text: str
    source: str
    page: int


def extract_pdf(uploaded_file) -> List[Chunk]:
    reader = PdfReader(uploaded_file)
    chunks = []
    for page_number, page in enumerate(reader.pages, start=1):
        words = (page.extract_text() or "").split()
        window, overlap, start = 180, 35, 0
        while start < len(words):
            piece = " ".join(words[start:start + window]).strip()
            if piece:
                chunks.append(Chunk(piece, uploaded_file.name, page_number))
            if start + window >= len(words):
                break
            start += window - overlap
    return chunks


class FinancialRAG:
    def __init__(self, chunks: List[Chunk]):
        if not chunks:
            raise ValueError("No readable text found in the uploaded PDF.")
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def retrieve(self, question: str, top_k: int = 4):
        query_vector = self.vectorizer.transform([question])
        scores = cosine_similarity(query_vector, self.matrix).ravel()
        best = scores.argsort()[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in best if scores[i] > 0]

    def answer(self, question: str, results):
        if not results:
            return "I couldn't find a relevant passage in the uploaded documents. Try rephrasing your question."
        context = "\n\n".join(f"[{c.source}, page {c.page}]\n{c.text}" for c, _ in results)
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if api_key:
            prompt = ("You are a careful financial-document assistant. Answer only using the "
                      "provided excerpts. If the answer is absent, say so. Do not invent "
                      "figures or give financial advice. Cite claims with [filename, page].\n\n"
                      f"DOCUMENT EXCERPTS:\n{context}\n\nQUESTION: {question}")
            url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
            try:
                response = requests.post(url, params={"key": api_key},
                    json={"contents": [{"parts": [{"text": prompt}]}],
                          "generationConfig": {"temperature": 0.2, "maxOutputTokens": 700}}, timeout=45)
                response.raise_for_status()
                return response.json()["candidates"][0]["content"]["parts"][0]["text"]
            except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
                return f"Gemini request failed; showing retrieved excerpts instead. ({exc})\n\n{context}"
        return "No Gemini API key is configured, so this is retrieval-only. Closest matching passages:\n\n" + context
