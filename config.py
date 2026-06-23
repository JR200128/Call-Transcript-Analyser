import os
import streamlit as st
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings

# Determine base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load env variables from .env in BASE_DIR or current working dir
load_dotenv(os.path.join(BASE_DIR, ".env"))
load_dotenv()  # Fallback to standard environment

# Vector DB storage path
CHROMA_DB_PATH = os.path.join(BASE_DIR, "chroma_db")
TRANSCRIPTS_DIR = os.path.join(BASE_DIR, "transcripts")

# Ensure transcripts dir exists
os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)
os.makedirs(CHROMA_DB_PATH, exist_ok=True)


def get_gemini_api_key():
    """Get Gemini API key from session state (sidebar input) or environment."""
    try:
        if "GEMINI_API_KEY" in st.session_state and st.session_state["GEMINI_API_KEY"]:
            return st.session_state["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "")


def get_groq_api_key():
    """Get Groq API key from session state (sidebar input) or environment."""
    try:
        if "GROQ_API_KEY" in st.session_state and st.session_state["GROQ_API_KEY"]:
            return st.session_state["GROQ_API_KEY"]
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "")


@st.cache_resource
def get_embeddings_model():
    """Initialize and cache the local HuggingFace embedding model (0 token cost)."""
    print("Loading HuggingFace Embeddings model sentence-transformers/all-MiniLM-L6-v2...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    print("Embeddings model loaded successfully.")
    return embeddings


def get_embeddings_model_standalone():
    """Non-cached version for use outside Streamlit context (e.g. tests)."""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
