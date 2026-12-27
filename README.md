# Financial Intelligence RAG Assistant

An educational Retrieval-Augmented Generation (RAG) app for asking questions about uploaded financial PDFs. It extracts PDF text, splits it into chunks, retrieves relevant passages with TF-IDF vector search, and can optionally use Google's Gemini API to draft a grounded answer with source-page references.

## Features
- Upload multiple text-based PDFs
- PDF text extraction and overlapping chunking
- TF-IDF vectorization and cosine-similarity retrieval
- Source filename and page references
- Optional Gemini answers grounded in retrieved excerpts
- Retrieval-only fallback when no API key is configured
- Streamlit UI and Docker deployment configuration for Render

## Run locally
```bash

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

## Optional Gemini setup
Set an environment variable named GEMINI_API_KEY before starting the app. Keep the key private and never commit it to GitHub. Without the key, document retrieval still works and the app displays matched excerpts instead of generating a natural-language answer.

## Deploy on Render
Create a Web Service from this repository and choose Docker runtime. The Dockerfile listens on Render's PORT (default 10000). For generated answers, add GEMINI_API_KEY under the service's Environment settings. The app also works in retrieval-only mode without it.

## Architecture
PDF upload → text extraction → overlapping chunks → TF-IDF vectors → cosine-similarity retrieval → optional Gemini answer → page-level source references.

## Limitations
- Learning/demo project, not a production financial research or advisory system.
- TF-IDF is sparse lexical vector search, not a neural embedding model or dedicated vector database.
- Scanned PDFs may require OCR, which is not included.
- Gemini answers depend on retrieved excerpts and must be checked against cited pages.
- Do not upload confidential or sensitive financial documents to a demo deployment.

## Disclaimer
Educational use only. Outputs may be incomplete or incorrect and are not investment, tax, legal, or financial advice.
