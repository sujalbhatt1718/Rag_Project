import os
import shutil
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

## Load environment variables

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing. Please add it to your .env file."
    )

# Configuration


PDF_PATH = "data/documents/sample.pdf"
CHROMA_PATH = "chroma_db"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Current Groq production model
LLM_MODEL = "openai/gpt-oss-20b"


# ---------------------------------------------------------
# Embedding Model
# ---------------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)


# ---------------------------------------------------------
# Load PDF
# ---------------------------------------------------------

def load_pdf(pdf_path):

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    return documents


# ---------------------------------------------------------
# Split Documents
# ---------------------------------------------------------

def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


# ---------------------------------------------------------
# Create Vector Database
# ---------------------------------------------------------

def create_vector_database(chunks):

    # Remove old database
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )

    return vectorstore

# Load Existing Vector Database


def load_vector_database():

    if not os.path.exists(CHROMA_PATH):
        return None

    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )

    return vectorstore

# Build RAG Database

def build_rag():

    documents = load_pdf(PDF_PATH)

    print(f"Loaded {len(documents)} pages.")

    chunks = split_documents(documents)

    print(f"Created {len(chunks)} chunks.")

    vectorstore = create_vector_database(chunks)

    print("ChromaDB created successfully.")

    return vectorstore

# LLM
llm = ChatGroq(
    model=LLM_MODEL,
    temperature=0.2,
    max_tokens=2048
)

# Prompt


prompt = ChatPromptTemplate.from_template(
    """
You are an intelligent document question-answering assistant.

Answer the user's question using ONLY the provided context.

Rules:

1. Do not make up information.
2. If the answer is not present in the context, say:
   "I could not find this information in the provided document."
3. Give a clear and concise answer.
4. When possible, explain the answer using information from the document.

Context:
{context}

Question:
{question}

Answer:
"""
)


def format_documents(documents):

    formatted_docs = []

    for doc in documents:

        page = doc.metadata.get("page", "Unknown")

        text = doc.page_content

        formatted_docs.append(
            f"[Page {page}]\n{text}"
        )

    return "\n\n".join(formatted_docs)



def ask_question(vectorstore, question):

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 4
        }
    )

    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        return (
            "I could not find relevant information "
            "in the provided document."
        ), []

    context = format_documents(retrieved_docs)

    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke(
        {
            "context": context,
            "question": question
        }
    )

    return answer, retrieved_docs

def get_sources(documents):

    sources = []

    for doc in documents:

        page = doc.metadata.get(
            "page",
            "Unknown"
        )

        source = doc.metadata.get(
            "source",
            "Unknown"
        )

        sources.append(
            {
                "source": source,
                "page": page
            }
        )

    return sources

