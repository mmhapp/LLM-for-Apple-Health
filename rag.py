"""Local retrieval-augmented generation over the project's knowledge files."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = BASE_DIR / "knowledge"
VECTOR_DIR = BASE_DIR / ".health_chroma"
COLLECTION = "health_knowledge"
CHUNK_SIZE = 1800
CHUNK_OVERLAP = 250


def _integrations() -> tuple[Any, Any, Any, Any, Any]:
    try:
        from langchain_chroma import Chroma
        from langchain_core.documents import Document
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_ollama import ChatOllama, OllamaEmbeddings
    except ImportError as exc:
        raise RuntimeError(
            "RAG dependencies are missing. Install requirements.txt in the active "
            "Python environment (pip install -r requirements.txt)."
        ) from exc
    return Chroma, Document, ChatPromptTemplate, ChatOllama, OllamaEmbeddings


def _split_text(text: str) -> list[str]:
    """Split text into overlapping character chunks without cutting every paragraph."""
    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + CHUNK_SIZE // 2, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - CHUNK_OVERLAP)
    return chunks


def ingest_knowledge(host: str, embedding_model: str) -> int:
    """Rebuild the persistent local vector index from knowledge/*.md and *.txt."""
    Chroma, Document, _, _, OllamaEmbeddings = _integrations()
    files = sorted([*KNOWLEDGE_DIR.glob("*.md"), *KNOWLEDGE_DIR.glob("*.txt")])
    if not files:
        raise RuntimeError(f"No .md or .txt documents found in {KNOWLEDGE_DIR}.")
    documents = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        for number, chunk in enumerate(_split_text(text)):
            documents.append(Document(
                page_content=chunk,
                metadata={"source": path.name, "chunk": number + 1},
            ))
    if not documents:
        raise RuntimeError("The knowledge files were empty; no index was created.")

    embeddings = OllamaEmbeddings(model=embedding_model, base_url=host)
    # Check that Ollama can embed before replacing a previously usable index.
    try:
        embeddings.embed_query(documents[0].page_content)
    except Exception as exc:
        raise RuntimeError(
            f"Could not connect to Ollama at {host} with embedding model "
            f"'{embedding_model}'. Check that Ollama is running and the model is installed. ({exc})"
        ) from exc
    # This directory is a generated index, so rebuilding it is deterministic.
    if VECTOR_DIR.exists():
        shutil.rmtree(VECTOR_DIR)
    vectorstore = Chroma(
        collection_name=COLLECTION,
        persist_directory=str(VECTOR_DIR),
        embedding_function=embeddings,
    )
    try:
        vectorstore.add_documents(documents)
    except Exception as exc:
        raise RuntimeError(
            f"Could not create embeddings with Ollama model '{embedding_model}' "
            f"at {host}. Check that Ollama is running and the model is installed. ({exc})"
        ) from exc
    (VECTOR_DIR / "embedding_model.txt").write_text(embedding_model, encoding="utf-8")
    return len(documents)


def answer_with_rag(
    question: str, health_data: str, model: str, host: str,
    embedding_model: str = "nomic-embed-text",
) -> str:
    """Retrieve grounded background and combine it with deterministic SQL results."""
    Chroma, _, ChatPromptTemplate, ChatOllama, OllamaEmbeddings = _integrations()
    if not VECTOR_DIR.exists():
        raise RuntimeError("The RAG index is missing. Run `python health.py ingest` first.")
    model_file = VECTOR_DIR / "embedding_model.txt"
    if not model_file.exists() or model_file.read_text(encoding="utf-8").strip() != embedding_model:
        raise RuntimeError(
            "The RAG index was built with a different embedding model. "
            "Run `python health.py ingest --embedding-model <model>` again, "
            "then use that same model with `cardio --rag --embedding-model <model>`."
        )
    embeddings = OllamaEmbeddings(model=embedding_model, base_url=host)
    vectorstore = Chroma(
        collection_name=COLLECTION,
        persist_directory=str(VECTOR_DIR),
        embedding_function=embeddings,
    )
    try:
        docs = vectorstore.similarity_search(question, k=4)
    except Exception as exc:
        raise RuntimeError(
            f"RAG retrieval failed. Check Ollama and embedding model "
            f"'{embedding_model}'. ({exc})"
        ) from exc
    retrieved = "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in docs
    ) or "No relevant knowledge documents were found."

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You answer questions about the user's health data cautiously.
Use the deterministic health measurements and retrieved documents as evidence.
Never diagnose, infer a medical condition, or invent values or sources. Say when
the available evidence does not answer the question. Cite retrieved document
filenames in square brackets. Distinguish general background from this person's
measurements, and recommend a healthcare professional for symptoms or concerns.
Answer concisely in English."""),
        ("human", "Question: {question}\n\nComputed measurements (SQL):\n{health_data}\n\nRetrieved background:\n{context}"),
    ])
    chain = prompt | ChatOllama(model=model, base_url=host, temperature=0.2)
    try:
        response = chain.invoke({
            "question": question,
            "health_data": health_data,
            "context": retrieved,
        })
    except Exception as exc:
        raise RuntimeError(f"RAG language-model call failed. Check Ollama. ({exc})") from exc
    content = getattr(response, "content", str(response)).strip()
    if not content:
        raise RuntimeError("The local model returned an empty RAG response.")
    return content
