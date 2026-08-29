
import os

import streamlit as st

from app import (
    build_rag,
    load_vector_database,
    ask_question,
    get_sources
)


# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="AI Document RAG",
    page_icon="🤖",
    layout="wide"
)


# ---------------------------------------------------------
# Custom Header
# ---------------------------------------------------------

st.title("🤖 AI Document RAG Assistant")

st.markdown(
    """
### Ask questions from your documents

Upload a PDF, build the knowledge base, and ask questions
using Retrieval-Augmented Generation.
"""
)


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

with st.sidebar:

    st.header("⚙️ RAG Settings")

    st.write(
        "Upload a PDF and create a vector database "
        "using ChromaDB."
    )

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"]
    )

    build_database = st.button(
        "🔨 Build Knowledge Base",
        use_container_width=True
    )


# ---------------------------------------------------------
# Handle PDF Upload
# ---------------------------------------------------------

if uploaded_file:

    os.makedirs(
        "data/documents",
        exist_ok=True
    )

    pdf_path = "data/documents/sample.pdf"

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success(
        f"Uploaded: {uploaded_file.name}"
    )


# ---------------------------------------------------------
# Build Database
# ---------------------------------------------------------

if build_database:

    if not uploaded_file:

        st.warning(
            "Please upload a PDF first."
        )

    else:

        with st.spinner(
            "Reading document and creating embeddings..."
        ):

            try:

                vectorstore = build_rag()

                st.session_state.vectorstore = vectorstore

                st.success(
                    "✅ Knowledge base created successfully!"
                )

            except Exception as e:

                st.error(
                    f"Error while creating database: {e}"
                )


# ---------------------------------------------------------
# Load Existing Database
# ---------------------------------------------------------

if "vectorstore" not in st.session_state:

    vectorstore = load_vector_database()

    if vectorstore:

        st.session_state.vectorstore = vectorstore


# ---------------------------------------------------------
# Chat History
# ---------------------------------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


# ---------------------------------------------------------
# Display Previous Messages
# ---------------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(
            message["content"]
        )


# ---------------------------------------------------------
# Chat Input
# ---------------------------------------------------------

question = st.chat_input(
    "Ask something about your document..."
)


if question:

    # Display user question

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):

        st.markdown(question)


    # Check database

    if "vectorstore" not in st.session_state:

        answer = (
            "⚠️ Please upload a PDF and build "
            "the knowledge base first."
        )

        sources = []

    else:

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching document..."
            ):

                try:

                    answer, documents = ask_question(
                        st.session_state.vectorstore,
                        question
                    )

                    sources = get_sources(
                        documents
                    )

                    st.markdown(answer)

                    # Sources
                    if sources:

                        st.markdown(
                            "### 📚 Sources"
                        )

                        unique_sources = set()

                        for source in sources:

                            key = (
                                source["source"],
                                source["page"]
                            )

                            if key not in unique_sources:

                                unique_sources.add(key)

                                st.write(
                                    f"📄 {source['source']} "
                                    f"| Page {source['page']}"
                                )

                except Exception as e:

                    answer = (
                        f"❌ Error: {str(e)}"
                    )

                    sources = []

                    st.error(answer)


    # Save assistant response

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )
