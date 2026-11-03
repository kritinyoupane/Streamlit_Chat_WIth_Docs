import os
import tempfile
from typing import List

import streamlit as st

from langchain_community.document_loaders import (
    UnstructuredExcelLoader,
    UnstructuredWordDocumentLoader,
    PyPDFLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings 
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain.chains import RetrievalQA

st.set_page_config(page_title="RAG Chatbot over Your Documents", layout="wide")

# Obtain OpenAI API key (from environment or user input)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    OPENAI_API_KEY = st.sidebar.text_input(
        "OpenAI API Key", type="password", help="Your key is only used in this session."
    )
    if OPENAI_API_KEY:
        os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

st.title("📄🧠 RAG Chatbot over Your Documents")


def load_docs_from_uploaded_files(uploaded_files: list) -> List[Document]:
    """Load documents from uploaded file objects (PDF/Word/Excel)."""
    docs: List[Document] = []
    for uploaded_file in uploaded_files:
        file_suffix = os.path.splitext(uploaded_file.name)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_suffix) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        try:
            if file_suffix == ".pdf":
                loader = PyPDFLoader(tmp_path)
            elif file_suffix in [".docx", ".doc"]:
                loader = UnstructuredWordDocumentLoader(tmp_path)
            elif file_suffix in [".xlsx", ".xls"]:
                loader = UnstructuredExcelLoader(tmp_path)
            else:
                st.warning(f"Unsupported file type: {uploaded_file.name}")
                continue
            file_docs = loader.load()
            for d in file_docs:
                d.metadata.setdefault("source", uploaded_file.name)
            docs.extend(file_docs)
            st.success(f"Loaded {len(file_docs)} docs from {uploaded_file.name}")
        except Exception as e:
            st.error(f"Error loading {uploaded_file.name}: {e}")
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return docs

def load_docs_from_directory(folder_path: str) -> List[Document]:
    """Load documents from all files in a given directory using appropriate loaders."""
    docs: List[Document] = []
    if not os.path.isdir(folder_path):
        return docs
    allowed_exts = [".pdf", ".docx", ".doc", ".xlsx", ".xls"]
    for filename in os.listdir(folder_path):
        if filename.startswith("."):  # skip hidden files
            continue
        file_path = os.path.join(folder_path, filename)
        if not os.path.isfile(file_path):
            continue
        ext = os.path.splitext(filename)[1].lower()
        if ext not in allowed_exts:
            st.warning(f"Unsupported file type in data directory: {filename}")
            continue
        try:
            if ext == ".pdf":
                loader = PyPDFLoader(file_path)
            elif ext in [".docx", ".doc"]:
                loader = UnstructuredWordDocumentLoader(file_path)
            elif ext in [".xlsx", ".xls"]:
                loader = UnstructuredExcelLoader(file_path)
            else:
                continue  # Should not happen due to ext filter
            file_docs = loader.load()
            for d in file_docs:
                d.metadata.setdefault("source", filename)
            docs.extend(file_docs)
            st.success(f"Loaded {len(file_docs)} docs from {filename}")
        except Exception as e:
            st.error(f"Error loading {filename}: {e}")
    return docs

def build_vectorstore(docs: List[Document]) -> FAISS:
    """Split documents into chunks, embed them, and store in a FAISS vector index."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = text_splitter.split_documents(docs)
    st.write(f"🔍 Created **{len(chunks)}** chunks.")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore

def get_qa_chain(vectorstore: FAISS) -> RetrievalQA:
    """Create a QA chain that uses the vectorstore for retrieval and a ChatOpenAI model for QA."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
    )
    return qa_chain


st.sidebar.header("Upload & Index Documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF / Word / Excel files",
    type=["pdf", "docx", "doc", "xlsx", "xls"],
    accept_multiple_files=True,
)

# Initialize or reset vectorstore in session state
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

# Button to build or rebuild the vector index
if st.sidebar.button("Build / Rebuild Index"):
    if not OPENAI_API_KEY:
        st.sidebar.error("Please provide an OpenAI API key first.")
    else:
        with st.spinner("Reading and indexing documents..."):
            docs: List[Document] = []
            docs.extend(load_docs_from_directory("data"))
            if uploaded_files:
                docs.extend(load_docs_from_uploaded_files(uploaded_files))
            if docs:
                vs = build_vectorstore(docs)
                st.session_state.vectorstore = vs
                st.sidebar.success("Vector index built successfully!")
            else:
                st.sidebar.warning("No documents found to index. Please upload files or add documents to the data folder.")


st.header("Chat with Your Documents")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask a question about your documents...")
if prompt:
    if not st.session_state.vectorstore:
        st.warning("Please upload or index documents first (click 'Build Index').")
    elif not OPENAI_API_KEY:
        st.error("Please provide an OpenAI API key in the sidebar.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                qa_chain = get_qa_chain(st.session_state.vectorstore)
                result = qa_chain.invoke({"query": prompt})
                answer = result["result"]
                source_docs = result.get("source_documents", [])
                st.markdown(answer)
                with st.expander("Sources used"):
                    for i, doc in enumerate(source_docs, start=1):
                        src = doc.metadata.get("source", "unknown")
                        st.write(f"{i}. **{src}**")
                        st.write(doc.page_content[:400] + "...")
        st.session_state.messages.append({"role": "assistant", "content": answer})