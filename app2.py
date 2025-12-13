import os
import tempfile
from collections import defaultdict

from sentence_transformers import CrossEncoder
import streamlit as st
import ollama

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from streamlit.runtime.uploaded_file_manager import UploadedFile

import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction


# ---------------- CONFIG ----------------
st.set_page_config(page_title="Document Processor", layout="wide")

# Track files uploaded in THIS session
if "current_files" not in st.session_state:
    st.session_state.current_files = set()


# ---------------- PROMPTS ----------------
system_prompt = """
You are an AI assistant answering questions strictly from the provided document context.

Rules:
- Use ONLY the given context
- Be detailed, structured, and descriptive
- Mention file names when relevant
- If information is missing, say so explicitly
- Do NOT hallucinate
"""

summary_prompt = """
Create a structured summary using ONLY the provided content.

Format:
1. Document Overview
2. Key Topics / Sections
3. Important Points
4. Conclusion / Takeaways

Rules:
- No external knowledge
- No assumptions
- Clear and concise
"""


# ---------------- DOCUMENT PROCESSING ----------------
def process_document(uploaded_file: UploadedFile) -> list[Document]:
    temp_file = tempfile.NamedTemporaryFile("wb", suffix=".pdf", delete=False)
    try:
        temp_file.write(uploaded_file.read())
        temp_file.flush()
        temp_file.close()

        loader = PyMuPDFLoader(temp_file.name)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=450,
            chunk_overlap=120,
            separators=["\n\n", "\n", ".", "?", "!", " "],
        )

        return splitter.split_documents(docs)
    finally:
        try:
            os.unlink(temp_file.name)
        except Exception:
            pass


# ---------------- VECTOR STORE ----------------
def get_vector_collection() -> chromadb.Collection:
    ollama_ef = OllamaEmbeddingFunction(
        url="http://localhost:11434/api/embeddings",
        model_name="nomic-embed-text:latest",
    )

    client = chromadb.PersistentClient(path="./demo-rag-chroma")

    return client.get_or_create_collection(
        name="rag_app",
        embedding_function=ollama_ef,
        metadata={"hnsw:space": "cosine"},
    )


def add_to_vector_collection(all_splits: list[Document], file_name: str):
    collection = get_vector_collection()

    documents, metadatas, ids = [], [], []

    for idx, split in enumerate(all_splits):
        documents.append(split.page_content)
        metadatas.append({
            "source_file": file_name,
            "chunk_id": idx
        })
        ids.append(f"{file_name}_{idx}")

    collection.upsert(documents=documents, metadatas=metadatas, ids=ids)


# ---------------- FILTERED QUERY (FIX) ----------------
def query_current_files(prompt: str, n_results: int = 15):
    """
    Query ONLY documents uploaded in the current session
    """
    if not st.session_state.current_files:
        return None

    return get_vector_collection().query(
        query_texts=[prompt],
        n_results=n_results,
        where={"source_file": {"$in": list(st.session_state.current_files)}},
        include=["documents", "metadatas"],
    )


# ---------------- LLM ----------------
def call_llm(context: str, prompt: str):
    response = ollama.chat(
        model="llama3.2",
        stream=True,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"""
Context:
{context}

Question:
{prompt}

Answer clearly and in detail.
"""
            },
        ],
    )

    for chunk in response:
        if not chunk["done"]:
            yield chunk["message"]["content"]


def summarize_text(context: str) -> str:
    return ollama.chat(
        model="llama3.2",
        messages=[
            {"role": "system", "content": summary_prompt},
            {"role": "user", "content": context},
        ],
    )["message"]["content"]


# ---------------- RE-RANKING ----------------
def re_ranks_cross_encoders(prompt: str, docs: list[str], metas: list[dict]) -> str:
    encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    ranks = encoder.rank(prompt, docs, top_k=5)

    context_blocks = []

    for r in ranks:
        meta = metas[r["corpus_id"]]
        context_blocks.append(
            f"""
FILE: {meta.get('source_file')}
CONTENT:
{docs[r['corpus_id']]}
"""
        )

    return "\n---\n".join(context_blocks)


# ---------------- UI ----------------
st.title("📄 Intelligent Document Processor")

with st.sidebar:
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )
    process_btn = st.button("Process Documents")
    summarize_btn = st.button("Generate Summaries")


# ---------------- PROCESS ----------------
if process_btn and uploaded_files:
    with st.spinner("Processing documents..."):
        st.session_state.current_files.clear()  # RESET session files

        for f in uploaded_files:
            name = f.name.replace(" ", "_").replace("-", "_").replace(".", "_")
            splits = process_document(f)
            add_to_vector_collection(splits, name)
            st.session_state.current_files.add(name)

    st.success("Documents processed successfully!")


# ---------------- SUMMARIES ----------------
if summarize_btn:
    st.header("📑 Summaries")

    if not st.session_state.current_files:
        st.warning("No files uploaded in this session.")
    else:
        collection = get_vector_collection()
        data = collection.get(
            include=["documents", "metadatas"],
            where={"source_file": {"$in": list(st.session_state.current_files)}},
        )

        file_chunks = defaultdict(list)

        for d, m in zip(data["documents"], data["metadatas"]):
            file_chunks[m["source_file"]].append(d)

        for file, chunks in file_chunks.items():
            with st.expander(f"Summary: {file}"):
                summary = summarize_text("\n".join(chunks[:20]))
                st.write(summary)


# ---------------- Q&A ----------------
st.divider()
st.header("Ask Questions")

prompt = st.text_area("Ask a question")
ask_btn = st.button("ASK")

if ask_btn and prompt:
    results = query_current_files(prompt)

    if not results or not results["documents"]:
        st.warning("No relevant information found in current uploads.")
    else:
        context = re_ranks_cross_encoders(
            prompt,
            results["documents"][0],
            results["metadatas"][0],
        )

        st.subheader("Answer")
        st.write_stream(call_llm(context, prompt))

        with st.expander("Context Used"):
            st.text(context)
