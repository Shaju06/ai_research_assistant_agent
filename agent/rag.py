# agent/rag.py

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter

embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"  # small, fast, good quality
)

vector_store = Chroma(
    collection_name="research_docs",
    embedding_function=embedding_model,
    persist_directory="./chroma_db",
)


def load_document(file_path: str):
    """
    Loads a PDF, splits it into chunks, stores in ChromaDB.
    Run this once per document.
    """
    print(f"\nLoading document: {file_path}")

    loader = PyPDFLoader(file_path)
    pages = loader.load()
    print(f"  → Loaded {len(pages)} pages")

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(pages)
    print(f"  → Split into {len(chunks)} chunks")

    vector_store.add_documents(chunks)
    print("  → Indexed into ChromaDB ✅")

    return len(chunks)


@tool
def search_documents(query: str) -> str:
    """
    Search through loaded documents to find relevant information.
    Use this when the user asks about document contents or specific topics
    that might be in the uploaded documents.
    """
    # similarity_search finds top k most relevant chunks
    results = vector_store.similarity_search(query, k=3)

    if not results:
        return "No relevant information found in documents."

    # Format results for the LLM to read
    formatted = []
    for i, doc in enumerate(results):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        formatted.append(
            f"[Chunk {i + 1} | Source: {source} | Page: {page}]\n{doc.page_content}"
        )

    return "\n\n".join(formatted)
