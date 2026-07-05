"""
RAG Engine — PDF Ingestion & Question Answering
=================================================
Core pipeline: PDF → Chunks → Embeddings → ChromaDB → Retrieval → Groq LLM
"""

import os
import shutil
import tempfile

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_history_aware_retriever
from langchain_core.messages import HumanMessage, AIMessage

# ── Config ────────────────────────────────────────────────────────────
load_dotenv()

CHROMA_PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "pdf_documents"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
GROQ_MODEL = "llama-3.3-70b-versatile"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
RETRIEVER_K = 4


# ── Embeddings (singleton) ───────────────────────────────────────────
_embeddings = None


def get_embeddings():
    """Get or create the HuggingFace embeddings model (cached)."""
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


# ── Vector Store ─────────────────────────────────────────────────────
def get_vectorstore():
    """Get or create the ChromaDB vector store."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=get_embeddings(),
    )


def vectorstore_has_documents():
    """Check if the vector store has any indexed documents."""
    try:
        vs = get_vectorstore()
        return len(vs.get()["ids"]) > 0
    except Exception:
        return False


# ── PDF Ingestion ────────────────────────────────────────────────────
def ingest_pdf(uploaded_file) -> dict:
    """
    Process an uploaded PDF file:
      1. Save to temp file (PyPDFLoader needs a file path)
      2. Extract text from all pages
      3. Split into chunks
      4. Embed and store in ChromaDB

    Args:
        uploaded_file: Streamlit UploadedFile object

    Returns:
        dict with ingestion stats: {pages, chunks, filename}
    """
    # Write uploaded file to a temp location for PyPDFLoader
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    try:
        # Load PDF pages
        loader = PyPDFLoader(tmp_path)
        pages = loader.load()

        if not pages:
            raise ValueError("Could not extract any text from this PDF.")

        # Add source metadata
        for page in pages:
            page.metadata["source"] = uploaded_file.name

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(pages)

        if not chunks:
            raise ValueError("PDF text could not be split into chunks.")

        # Store in ChromaDB
        vectorstore = get_vectorstore()
        vectorstore.add_documents(chunks)

        return {
            "filename": uploaded_file.name,
            "pages": len(pages),
            "chunks": len(chunks),
        }

    finally:
        # Clean up temp file
        os.unlink(tmp_path)


# ── RAG Chain ────────────────────────────────────────────────────────
def get_rag_chain():
    """
    Build a conversational RAG chain:
      - History-aware retriever (reformulates questions using chat history)
      - Stuff documents chain (injects retrieved context into the prompt)
      - Combined retrieval chain
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not set. Check your .env file.")

    llm = ChatGroq(
        api_key=api_key,
        model=GROQ_MODEL,
        temperature=0.3,  # Lower temp for factual RAG answers
        max_tokens=1024,
    )

    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVER_K},
    )

    # ── Contextualize question (handle follow-ups) ───────────────
    contextualize_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Given the chat history and the latest user question, "
            "reformulate the question to be a standalone question that "
            "can be understood without the chat history. Do NOT answer "
            "the question — only reformulate it if needed, otherwise "
            "return it as-is.",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_prompt
    )

    # ── Answer question using retrieved context ──────────────────
    qa_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful assistant that answers questions based on "
            "the provided document context. Follow these rules:\n\n"
            "1. Answer ONLY from the provided context below.\n"
            "2. If the context doesn't contain enough information, say so "
            "   honestly — do not make up information.\n"
            "3. Be concise but thorough. Use bullet points when listing "
            "   multiple items.\n"
            "4. When relevant, mention which page the information came from.\n\n"
            "Context:\n{context}",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)

    return create_retrieval_chain(history_aware_retriever, question_answer_chain)


# ── Query ────────────────────────────────────────────────────────────
def ask_question(question: str, chat_history: list) -> dict:
    """
    Ask a question against the indexed documents.

    Args:
        question: The user's question
        chat_history: List of (human_msg, ai_msg) tuples

    Returns:
        dict with {answer: str, sources: list[Document]}
    """
    chain = get_rag_chain()

    # Convert history tuples to LangChain message objects
    lc_history = []
    for human_msg, ai_msg in chat_history:
        lc_history.append(HumanMessage(content=human_msg))
        lc_history.append(AIMessage(content=ai_msg))

    result = chain.invoke({
        "input": question,
        "chat_history": lc_history,
    })

    return {
        "answer": result["answer"],
        "sources": result.get("context", []),
    }


# ── Clear ────────────────────────────────────────────────────────────
def clear_vectorstore():
    """Delete the ChromaDB collection and its persisted data."""
    try:
        vs = get_vectorstore()
        vs.delete_collection()
    except Exception:
        pass

    # Also remove the directory to ensure a clean slate
    if os.path.exists(CHROMA_PERSIST_DIR):
        shutil.rmtree(CHROMA_PERSIST_DIR, ignore_errors=True)
