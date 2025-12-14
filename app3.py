import os
import tempfile
from collections import defaultdict
from datetime import datetime

from sentence_transformers import CrossEncoder
import streamlit as st
import ollama

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction

from sqlalchemy import create_engine, Column, Integer, String, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker


# ---------------- CONFIG ----------------
st.set_page_config(page_title="Document Processor", layout="wide")

if "current_files" not in st.session_state:
    st.session_state.current_files = set()


# ---------------- POSTGRES CONFIG ----------------
DATABASE_URL = "postgresql+psycopg2://postgres:ZCUS3949@localhost:5432/idp"

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()


class FileMeta(Base):
    __tablename__ = "files"

    id = Column(Integer, primary_key=True)
    file_name = Column(String, unique=True, index=True, nullable=False)
    file_size = Column(Integer, nullable=False)
    uploaded_at = Column(DateTime, default=datetime.utcnow)


Base.metadata.create_all(bind=engine)


# ---------------- PROMPTS ----------------
system_prompt = """
You are an AI assistant answering questions strictly from the provided document context.

Rules:
- Use ONLY the given context
- Be detailed and structured
- Mention file names when relevant
- Do NOT hallucinate
"""

summary_prompt = """
Create a structured summary using ONLY the provided content.

Format:
1. Document Overview
2. Key Topics / Sections
3. Important Points
4. Conclusion / Takeaways
"""


# ---------------- DOCUMENT PROCESSING ----------------
def process_document(uploaded_file) -> list[Document]:
    temp_file = tempfile.NamedTemporaryFile("wb", suffix=".pdf", delete=False)
    try:
        temp_file.write(uploaded_file.read())
        temp_file.close()

        loader = PyMuPDFLoader(temp_file.name)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=450,
            chunk_overlap=120,
        )

        return splitter.split_documents(docs)
    finally:
        os.unlink(temp_file.name)


# ---------------- VECTOR STORE ----------------
def get_vector_collection():
    ef = OllamaEmbeddingFunction(
        url="http://localhost:11434/api/embeddings",
        model_name="nomic-embed-text:latest",
    )
    client = chromadb.PersistentClient(path="./demo-rag-chroma")
    return client.get_or_create_collection("rag_app", embedding_function=ef)


def add_to_vector_collection(splits, file_name):
    col = get_vector_collection()
    col.upsert(
        documents=[s.page_content for s in splits],
        metadatas=[{"source_file": file_name} for _ in splits],
        ids=[f"{file_name}_{i}" for i in range(len(splits))],
    )


# ---------------- FILTERED QUERY ----------------
def query_current_files(prompt):
    return get_vector_collection().query(
        query_texts=[prompt],
        n_results=15,
        where={"source_file": {"$in": list(st.session_state.current_files)}},
        include=["documents", "metadatas"],
    )


# ---------------- LLM ----------------
def call_llm(context, prompt):
    response = ollama.chat(
        model="llama3.2",
        stream=True,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{prompt}"},
        ],
    )
    for c in response:
        if not c["done"]:
            yield c["message"]["content"]


def summarize_text(text):
    return ollama.chat(
        model="llama3.2",
        messages=[
            {"role": "system", "content": summary_prompt},
            {"role": "user", "content": text},
        ],
    )["message"]["content"]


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
    db = SessionLocal()
    st.session_state.current_files.clear()

    for f in uploaded_files:
        file_name = f.name.replace(" ", "_").replace("-", "_").replace(".", "_")
        file_size = f.size

        # --------- DUPLICATE CHECK ----------
        existing = db.query(FileMeta).filter_by(file_name=file_name).first()
        if existing:
            st.info(f"⚠️ {file_name} already uploaded earlier — skipping DB insert.")
        else:
            db.add(FileMeta(
                file_name=file_name,
                file_size=file_size,
                uploaded_at=datetime.utcnow(),
            ))
            db.commit()
            st.success(f"✅ Stored metadata for {file_name}")

        # --------- CONTINUE NORMAL FLOW ----------
        splits = process_document(f)
        add_to_vector_collection(splits, file_name)
        st.session_state.current_files.add(file_name)

    db.close()
    st.success("Processing completed!")


# ---------------- SUMMARIES ----------------
if summarize_btn:
    st.header("📑 Summaries")

    collection = get_vector_collection()
    data = collection.get(
        where={"source_file": {"$in": list(st.session_state.current_files)}},
        include=["documents", "metadatas"],
    )

    grouped = defaultdict(list)
    for d, m in zip(data["documents"], data["metadatas"]):
        grouped[m["source_file"]].append(d)

    for file, chunks in grouped.items():
        with st.expander(f"Summary: {file}"):
            st.write(summarize_text("\n".join(chunks[:20])))


# ---------------- Q&A ----------------
st.divider()
st.header("Ask Questions (Current Uploads Only)")

q = st.text_area("Ask a question")
if st.button("ASK") and q:
    res = query_current_files(q)
    context = "\n".join(res["documents"][0])
    st.write_stream(call_llm(context, q))
