# Streamlit Chat With Docs

A Streamlit app that lets you chat with your own documents. Upload PDF, Word, or Excel files, index them, and ask questions in natural language. Answers are generated with OpenAI models using Retrieval-Augmented Generation (RAG), and every answer shows the source passages it was based on.

## Features

- **Multiple file types:** PDF (`.pdf`), Word (`.docx`, `.doc`) and Excel (`.xlsx`, `.xls`).
- **Two ways to add documents:** upload files in the sidebar, or drop them in a local `data/` folder.
- **Semantic search:** documents are split into overlapping chunks, embedded with OpenAI `text-embedding-3-small`, and stored in an in-memory FAISS index.
- **Grounded answers:** the top 5 matching chunks are passed to a ChatOpenAI model (temperature 0) through a LangChain `RetrievalQA` chain.
- **Source transparency:** a "Sources used" expander shows which files and passages were used.
- **Chat history:** the conversation is kept for the duration of the session.

## How it works

1. Documents are loaded with LangChain loaders (`PyPDFLoader`, `UnstructuredWordDocumentLoader`, `UnstructuredExcelLoader`).
2. Text is split with `RecursiveCharacterTextSplitter` (1000 characters, 200 overlap).
3. Chunks are embedded and indexed in FAISS.
4. For each question, the most relevant chunks are retrieved and sent to the LLM along with the question.

## Getting started

### Prerequisites

- Python 3.10+
- An [OpenAI API key](https://platform.openai.com/api-keys)

### Installation

```bash
git clone git@github.com:kritinyoupane/Streamlit_Chat_WIth_Docs.git
cd Streamlit_Chat_WIth_Docs
python -m venv venv
source venv/bin/activate
pip install streamlit langchain langchain-community langchain-openai faiss-cpu pypdf unstructured openpyxl python-docx
```

### Configuration

Set your API key as an environment variable, or paste it into the sidebar when the app starts:

```bash
export OPENAI_API_KEY="sk-..."
```

### Run

```bash
streamlit run chat_with_documents.py
```

## Usage

1. Upload one or more documents in the sidebar (and/or place files in a `data/` folder).
2. Click **Build / Rebuild Index**.
3. Ask questions in the chat box and expand **Sources used** to see where each answer came from.

## Project structure

```
chat_with_documents.py   # Streamlit app (loading, indexing, retrieval, chat UI)
data/                    # Optional: documents indexed automatically on build
```

## Notes

- The vector index lives in session memory and is rebuilt each time you click the build button.
- Your documents' text is sent to OpenAI for embedding and answering.
