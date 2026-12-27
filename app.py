import streamlit as st
from rag import FinancialRAG, extract_pdf

st.set_page_config(page_title="Financial Intelligence RAG Assistant", page_icon="📄", layout="wide")
st.title("📄 Financial Intelligence RAG Assistant")
st.caption("Ask questions about your financial PDFs and inspect the exact source pages.")

with st.sidebar:
    st.header("About this project")
    st.write("Upload PDFs, retrieve relevant passages with TF-IDF search, and optionally generate grounded answers with Gemini.")
    st.info("Educational demo only. It does not provide investment, tax, legal, or personal financial advice.")
    if st.button("Clear uploaded documents"):
        for key in ("rag_engine", "doc_names", "chunk_count", "upload_signature"):
            st.session_state.pop(key, None)
        st.rerun()

uploads = st.file_uploader("Upload text-based PDF documents", type=["pdf"], accept_multiple_files=True)
if uploads:
    signature = tuple((f.name, f.size) for f in uploads)
    if st.session_state.get("upload_signature") != signature:
        all_chunks, errors = [], []
        for file in uploads:
            try:
                all_chunks.extend(extract_pdf(file))
            except Exception as exc:
                errors.append(f"{file.name}: {exc}")
        if all_chunks:
            st.session_state.rag_engine = FinancialRAG(all_chunks)
            st.session_state.doc_names = [f.name for f in uploads]
            st.session_state.chunk_count = len(all_chunks)
            st.session_state.upload_signature = signature
        for error in errors:
            st.error(error)

if "rag_engine" in st.session_state:
    st.success(f"Indexed {len(st.session_state.doc_names)} PDF(s) into {st.session_state.chunk_count} text chunks.")
    question = st.text_input("Ask a question", placeholder="What fees or interest rates are mentioned?")
    if st.button("Find answer", type="primary", disabled=not bool(question.strip())):
        with st.spinner("Searching your documents..."):
            matches = st.session_state.rag_engine.retrieve(question)
            answer = st.session_state.rag_engine.answer(question, matches)
        st.subheader("Answer")
        st.write(answer)
        st.subheader("Retrieved sources")
        if matches:
            for chunk, score in matches:
                with st.expander(f"{chunk.source} · page {chunk.page} · relevance {score:.3f}"):
                    st.write(chunk.text)
        else:
            st.write("No matching passages found.")
else:
    st.markdown("### How it works\n1. Upload financial PDFs.\n2. Extract text and split it into chunks.\n3. TF-IDF converts text into searchable vectors and finds relevant passages.\n4. If GEMINI_API_KEY is configured, Gemini drafts a grounded answer with page citations. Without a key, retrieved passages are shown directly.")

st.divider()
st.caption("Built with Python · Streamlit · PyPDF · scikit-learn · optional Gemini API")
