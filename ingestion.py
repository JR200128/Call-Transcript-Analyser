import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma   # updated from deprecated langchain_community.vectorstores
import config


def _get_vectorstore(embeddings=None):
    """Helper to build a Chroma vectorstore handle."""
    if embeddings is None:
        # Try cached version first; fall back to standalone for non-Streamlit context
        try:
            embeddings = config.get_embeddings_model()
        except Exception:
            embeddings = config.get_embeddings_model_standalone()
    return Chroma(
        collection_name="call_transcripts",
        embedding_function=embeddings,
        persist_directory=config.CHROMA_DB_PATH,
    )


def ingest_transcript(file_path: str) -> str:
    """
    Ingests a raw, diarized transcript file into the local ChromaDB.

    Splits the content into chunks (800 chars, 100 overlap), embeds them using
    a local sentence-transformer model, and upserts them into ChromaDB tagged
    with the transcript filename so each transcript is independently queryable.

    Args:
        file_path: Absolute path to the transcript .txt file.

    Returns:
        The transcript basename used as the source filter identifier.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Transcript file not found at {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    transcript_name = os.path.basename(file_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_text(content)

    vectorstore = _get_vectorstore()

    # Remove any stale chunks for this file to prevent duplicates
    try:
        existing = vectorstore.get(where={"source": transcript_name})
        if existing and existing.get("ids"):
            vectorstore.delete(existing["ids"])
            print(f"Cleared {len(existing['ids'])} old chunks for {transcript_name}")
    except Exception as e:
        print(f"Could not clear old chunks (may not exist yet): {e}")

    metadatas = [{"source": transcript_name, "chunk_index": i} for i in range(len(chunks))]
    vectorstore.add_texts(texts=chunks, metadatas=metadatas)

    print(f"Ingested {len(chunks)} chunks from '{transcript_name}' into ChromaDB.")
    return transcript_name


def query_transcript(query_text: str, transcript_name: str, k: int = 4):
    """
    Performs semantic similarity search over ChromaDB, filtered to one transcript.

    Args:
        query_text:      The natural-language query.
        transcript_name: The source filename used as a metadata filter.
        k:               Number of top chunks to return.

    Returns:
        List of matching chunk strings.
    """
    vectorstore = _get_vectorstore()
    results = vectorstore.similarity_search(
        query_text,
        k=k,
        filter={"source": transcript_name},
    )
    return [doc.page_content for doc in results]
