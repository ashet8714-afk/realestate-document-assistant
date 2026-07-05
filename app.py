"""
PDF RAG App — Streamlit UI
============================
Upload a PDF, ask questions, get answers grounded in the document.
Powered by Groq (LLM) + ChromaDB (vector store).
"""

import os
import streamlit as st
from dotenv import load_dotenv

from rag_engine import (
    ingest_pdf,
    ask_question,
    clear_vectorstore,
    vectorstore_has_documents,
)

# ── Page Config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="PDF RAG — Ask Your Documents",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load env ─────────────────────────────────────────────────────────
load_dotenv()

# ── Custom CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Global ─────────────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* ── Header ─────────────────────────────────────────────── */
    .app-header {
        text-align: center;
        padding: 1.5rem 0 1rem;
        margin-bottom: 1rem;
    }

    .app-header h1 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }

    .app-header p {
        color: #8b8fa3;
        font-size: 1rem;
        margin: 0;
    }

    /* ── Sidebar ────────────────────────────────────────────── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1c2e 0%, #16182a 100%);
    }

    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #c4c7e0;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    /* ── Stats cards ────────────────────────────────────────── */
    .stats-card {
        background: linear-gradient(135deg, #232640 0%, #1e2038 100%);
        border: 1px solid rgba(102, 126, 234, 0.2);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
    }

    .stats-card .label {
        color: #8b8fa3;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }

    .stats-card .value {
        color: #e0e2f0;
        font-size: 1.3rem;
        font-weight: 600;
        margin-top: 0.2rem;
    }

    /* ── Source chips ───────────────────────────────────────── */
    .source-chip {
        display: inline-block;
        background: rgba(102, 126, 234, 0.15);
        border: 1px solid rgba(102, 126, 234, 0.3);
        color: #a0b0f0;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.78rem;
        margin: 0.2rem 0.3rem 0.2rem 0;
    }

    /* ── Empty state ───────────────────────────────────────── */
    .empty-state {
        text-align: center;
        padding: 4rem 2rem;
        color: #6b7094;
    }

    .empty-state .icon {
        font-size: 4rem;
        margin-bottom: 1rem;
        opacity: 0.6;
    }

    .empty-state h3 {
        color: #9498b5;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }

    .empty-state p {
        font-size: 0.95rem;
        max-width: 400px;
        margin: 0 auto;
        line-height: 1.6;
    }

    /* ── Processing banner ─────────────────────────────────── */
    .processing-banner {
        background: linear-gradient(135deg, #1a3a2a 0%, #1e2a1e 100%);
        border: 1px solid rgba(72, 199, 142, 0.3);
        border-radius: 10px;
        padding: 0.8rem 1rem;
        color: #48c78e;
        font-size: 0.88rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ── Session State Initialization ─────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # List of (human, ai) tuples

if "indexed_docs" not in st.session_state:
    st.session_state.indexed_docs = []  # Track indexed file names

if "total_chunks" not in st.session_state:
    st.session_state.total_chunks = 0


# ── API Key Check ────────────────────────────────────────────────────
def check_api_key():
    key = os.getenv("GROQ_API_KEY")
    if not key or key == "your_groq_api_key_here":
        return False
    return True


# ── Sidebar ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📄 Document Upload")

    # API key status
    if check_api_key():
        st.success("✅ Groq API key loaded", icon="🔑")
    else:
        st.error("❌ Groq API key missing")
        st.caption("Copy `.env.example` → `.env` and add your key from [console.groq.com](https://console.groq.com/keys)")
        st.stop()

    st.divider()

    # File uploader
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload a PDF document to ask questions about.",
    )

    if uploaded_file:
        # Check if already indexed
        already_indexed = uploaded_file.name in st.session_state.indexed_docs

        if already_indexed:
            st.info(f"✅ **{uploaded_file.name}** is already indexed.")
        else:
            if st.button("⚡ Process PDF", use_container_width=True, type="primary"):
                with st.spinner("Processing..."):
                    try:
                        # Show progress stages
                        progress_text = st.empty()

                        progress_text.markdown(
                            '<div class="processing-banner">📖 Extracting text from PDF...</div>',
                            unsafe_allow_html=True,
                        )
                        stats = ingest_pdf(uploaded_file)

                        progress_text.markdown(
                            '<div class="processing-banner">✅ Processing complete!</div>',
                            unsafe_allow_html=True,
                        )

                        # Update state
                        st.session_state.indexed_docs.append(stats["filename"])
                        st.session_state.total_chunks += stats["chunks"]

                        st.success(
                            f"Indexed **{stats['filename']}** — "
                            f"{stats['pages']} pages, {stats['chunks']} chunks",
                            icon="🎉",
                        )
                        st.rerun()

                    except Exception as e:
                        st.error(f"Failed to process PDF: {e}")

    st.divider()

    # ── Knowledge Base Status ────────────────────────────────────
    st.markdown("### 📚 Knowledge Base")

    if st.session_state.indexed_docs:
        st.markdown(
            f'<div class="stats-card">'
            f'<div class="label">Documents Indexed</div>'
            f'<div class="value">{len(st.session_state.indexed_docs)}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="stats-card">'
            f'<div class="label">Total Chunks</div>'
            f'<div class="value">{st.session_state.total_chunks}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("**Indexed files:**")
        for doc in st.session_state.indexed_docs:
            st.markdown(f'<span class="source-chip">📄 {doc}</span>', unsafe_allow_html=True)

        st.divider()

        # Clear buttons
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ Clear KB", use_container_width=True):
                clear_vectorstore()
                st.session_state.indexed_docs = []
                st.session_state.total_chunks = 0
                st.session_state.messages = []
                st.session_state.chat_history = []
                st.rerun()
        with col2:
            if st.button("💬 Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.session_state.chat_history = []
                st.rerun()
    else:
        st.caption("No documents indexed yet. Upload a PDF above to get started.")

    st.divider()
    st.caption(
        "**Stack:** Groq `llama-3.3-70b` · ChromaDB · "
        "HuggingFace Embeddings · LangChain"
    )


# ── Main Content ─────────────────────────────────────────────────────
st.markdown(
    '<div class="app-header">'
    "<h1>📄 PDF RAG Assistant</h1>"
    "<p>Upload a PDF and ask questions — answers are grounded in your document</p>"
    "</div>",
    unsafe_allow_html=True,
)

# ── Empty State ──────────────────────────────────────────────────────
has_docs = len(st.session_state.indexed_docs) > 0

if not has_docs and not st.session_state.messages:
    st.markdown(
        '<div class="empty-state">'
        '<div class="icon">📂</div>'
        "<h3>No documents loaded</h3>"
        "<p>Upload a PDF in the sidebar and click <strong>Process PDF</strong> "
        "to start asking questions about your document.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

# ── Chat History Display ─────────────────────────────────────────────
for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar=message.get("avatar")):
        st.markdown(message["content"])

        # Show sources if available
        if message.get("sources"):
            with st.expander(f"📋 Sources ({len(message['sources'])} chunks)"):
                for i, source in enumerate(message["sources"]):
                    page_num = source.metadata.get("page", "?")
                    file_name = source.metadata.get("source", "unknown")
                    st.markdown(f"**Chunk {i + 1}** — `{file_name}`, page {int(page_num) + 1}")
                    st.caption(source.page_content[:300] + ("..." if len(source.page_content) > 300 else ""))
                    if i < len(message["sources"]) - 1:
                        st.divider()

# ── Chat Input ───────────────────────────────────────────────────────
if prompt := st.chat_input(
    "Ask a question about your PDF..." if has_docs else "Upload a PDF first...",
    disabled=not has_docs,
):
    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
        "avatar": "👤",
    })
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Thinking..."):
            try:
                result = ask_question(prompt, st.session_state.chat_history)
                answer = result["answer"]
                sources = result["sources"]

                st.markdown(answer)

                # Show source chunks
                if sources:
                    with st.expander(f"📋 Sources ({len(sources)} chunks)"):
                        for i, source in enumerate(sources):
                            page_num = source.metadata.get("page", "?")
                            file_name = source.metadata.get("source", "unknown")
                            st.markdown(f"**Chunk {i + 1}** — `{file_name}`, page {int(page_num) + 1}")
                            st.caption(source.page_content[:300] + ("..." if len(source.page_content) > 300 else ""))
                            if i < len(sources) - 1:
                                st.divider()

                # Save to state
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "avatar": "🤖",
                    "sources": sources,
                })
                st.session_state.chat_history.append((prompt, answer))

            except Exception as e:
                error_msg = f"⚠️ Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                    "avatar": "🤖",
                })
