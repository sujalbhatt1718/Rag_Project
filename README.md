# AI Document RAG Assistant

A Streamlit application that lets you upload a PDF, build a searchable knowledge base, and ask questions grounded in that document.

The application uses Retrieval-Augmented Generation (RAG): it splits PDF content into chunks, creates embeddings with a Hugging Face sentence-transformer model, stores them in ChromaDB, retrieves the most relevant chunks, and sends that context to Groq for an answer.

## Features

- Upload a PDF from the browser
- Build a local ChromaDB vector database
- Ask natural-language questions about the uploaded document
- Show the document and page for retrieved sources
- Restrict answers to the retrieved document context

## Tech stack

- [Streamlit](https://streamlit.io/) for the web interface
- LangChain for the RAG pipeline
- Hugging Face `all-MiniLM-L6-v2` for embeddings
- ChromaDB for local vector storage
- Groq (`openai/gpt-oss-20b`) for answer generation

## Prerequisites

- Python 3.14 (as configured in `.python-version`)
- A Groq API key

## Installation

1. Clone the repository and enter the project directory:

   ```bash
   git clone https://github.com/sujalbhatt1718/Rag_Project.git
   cd Rag_Project
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows PowerShell
   .\.venv\Scripts\Activate.ps1
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the project root and add your Groq API key:

   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

   `.env` is deliberately excluded from Git so that keys are never uploaded.

## Run the app

```bash
streamlit run streamlit_UI.py
```

In the app:

1. Upload a PDF.
2. Select **Build Knowledge Base**.
3. Ask questions in the chat box.

The generated database is stored locally in `chroma_db/` and is also excluded from Git.

## Project structure

```text
Rag_Project/
├── app.py                 # PDF ingestion, embeddings, retrieval, and LLM logic
├── streamlit_UI.py        # Streamlit interface
├── data/documents/        # Uploaded/sample PDF files
├── requirements.txt       # Python dependencies
└── .env                   # Local Groq API key (not committed)
```

## Notes

- Building a new knowledge base replaces the prior local ChromaDB database.
- The model is instructed to answer only from retrieved document context. If the information is absent, it reports that it could not find it in the document.
