
import streamlit as st
import faiss
import numpy as np

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq

import hashlib


# ============================================================
# 1. STREAMLIT PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚",
    layout="wide"
)

st.title("📚 PDF Chatbot - Ask Your Documents")
st.caption(
    "Upload a PDF and ask questions. "
    "AI will answer using your document only."
)


# ============================================================
# 2. LOAD EMBEDDING MODEL (CACHED)
# ============================================================

@st.cache_resource
def load_embedding_model():

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    return model


# ============================================================
# 3. EXTRACT TEXT FROM PDF PAGE BY PAGE
# ============================================================

def extract_pdf_text(file_bytes):

    reader = PdfReader(
        __import__("io").BytesIO(file_bytes)
    )

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        try:
            text = page.extract_text()

            # Skip empty or scanned pages
            if not text or not text.strip():
                continue

            pages.append({
                "page": page_number,
                "text": text.strip()
            })

        except Exception:
            # Skip pages that cannot be extracted
            continue

    return pages


# ============================================================
# 4. SPLIT TEXT INTO OVERLAPPING CHUNKS
# ============================================================

def create_chunks(pages, chunk_size=800, overlap=100):

    chunks = []

    step = chunk_size - overlap

    for page in pages:

        text = page["text"]
        page_number = page["page"]

        start = 0

        while start < len(text):

            chunk_text = text[start:start + chunk_size]

            if chunk_text.strip():

                chunks.append(
                    f"[Page {page_number}]\n{chunk_text}"
                )

            start += step

    return chunks


# ============================================================
# 5. BUILD FAISS VECTOR INDEX (CACHED)
# ============================================================

@st.cache_resource(show_spinner="Processing PDF and creating vector index...")

def build_faiss_index(file_bytes, file_name):

    # Load embedding model
    model = load_embedding_model()

    # Extract PDF text
    pages = extract_pdf_text(file_bytes)

    if not pages:
        raise ValueError(
            "No readable text found in this PDF. "
            "Scanned/image-only PDFs require OCR."
        )

    # Split text into chunks
    chunks = create_chunks(pages)

    if not chunks:
        raise ValueError("No text chunks could be created.")

    # Convert chunks into embeddings
    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    # Create FAISS index
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    # Add embeddings to FAISS
    index.add(embeddings)

    return index, chunks, len(pages)


# ============================================================
# 6. RETRIEVE TOP 4 RELEVANT CHUNKS
# ============================================================

def retrieve_chunks(question, index, chunks, model, k=4):

    # Convert question into embedding
    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    question_embedding = np.asarray(
        question_embedding,
        dtype=np.float32
    )

    # Search FAISS index
    number_of_results = min(k, index.ntotal)

    scores, indices = index.search(
        question_embedding,
        number_of_results
    )

    retrieved_chunks = []

    for position, chunk_index in enumerate(indices[0]):

        if chunk_index == -1:
            continue

        retrieved_chunks.append({
            "text": chunks[chunk_index],
            "score": float(scores[0][position])
        })

    return retrieved_chunks


# ============================================================
# 7. GENERATE ANSWER USING GROQ API
# ============================================================

def generate_answer(question, retrieved_chunks, api_key):

    client = Groq(api_key=api_key)

    # Combine retrieved PDF chunks
    context = "\n\n".join(
        chunk["text"]
        for chunk in retrieved_chunks
    )

    system_prompt = """
You are a strict PDF document question-answering assistant.

Your task is to answer questions using ONLY the
information provided in the retrieved document context.

STRICT RULES:

1. Use only the retrieved context to answer.
2. Never use your outside knowledge or make assumptions.
3. Do not invent facts, explanations, or references.
4. Include page citations using the exact format [Page X].
5. Cite the relevant page number for every factual claim
   whenever the page information is available.
6. If the answer is not present in the retrieved context,
   respond with exactly:

   I could not find this information in the uploaded document.

7. If the question asks for information that is only
   partially available, explain only what the context supports.
8. Keep answers clear, accurate, and beginner-friendly.

The uploaded document is your only source of truth.
"""

    user_prompt = f"""
RETRIEVED DOCUMENT CONTEXT:

{context}


USER QUESTION:

{question}


Answer strictly according to the retrieved context.
Include page citations.
"""

    response = client.chat.completions.create(

        model="llama-3.1-8b-instant",

        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],

        temperature=0.1,

        max_tokens=1024
    )

    return response.choices[0].message.content


# ============================================================
# 8. SIDEBAR CONFIGURATION
# ============================================================

st.sidebar.title("⚙️ Settings")

uploaded_file = st.sidebar.file_uploader(
    "📄 Upload your PDF document",
    type=["pdf"]
)


# Automatically load API key from Streamlit secrets
try:
    secret_api_key = st.secrets.get("GROQ_API_KEY", "")
except Exception:
    secret_api_key = ""


api_key = st.sidebar.text_input(
    "Groq API Key",
    value=secret_api_key,
    type="password",
    placeholder="Enter your Groq API key"
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Upload a PDF, wait for indexing, "
    "and start asking questions."
)

st.sidebar.markdown(
    "**Embedding Model:** all-MiniLM-L6-v2"
)

st.sidebar.markdown(
    "**Vector Database:** FAISS"
)

st.sidebar.markdown(
    "**LLM:** Llama 3.1 8B Instant"
)


# ============================================================
# 9. INITIALIZE CHAT HISTORY
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ============================================================
# 10. PROCESS UPLOADED PDF
# ============================================================

if uploaded_file is not None:

    file_bytes = uploaded_file.getvalue()

    # Create a fingerprint for the uploaded document
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    document_id = (
        uploaded_file.name + "_" + file_hash
    )

    # Clear previous conversation when a new document is uploaded
    if st.session_state.get("document_id") != document_id:

        st.session_state.messages = []

        st.session_state.document_id = document_id

    try:

        with st.spinner("Preparing your PDF document..."):

            index, chunks, total_pages = build_faiss_index(
                file_bytes,
                uploaded_file.name
            )

        # Store index information in session state
        st.session_state.index = index
        st.session_state.chunks = chunks
        st.session_state.total_pages = total_pages
        st.session_state.file_name = uploaded_file.name

        st.success(
            f"✅ PDF Ready! {total_pages} readable pages "
            f"and {len(chunks)} text chunks indexed."
        )

    except Exception as error:

        st.error(
            f"Error processing PDF: {str(error)}"
        )

        st.stop()


# ============================================================
# 11. DISPLAY CHAT HISTORY
# ============================================================

if uploaded_file is None:

    st.info(
        "👈 Please upload a PDF document from the sidebar "
        "to start chatting."
    )

else:

    # Load embedding model
    embedding_model = load_embedding_model()

    # Display previous messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            # Show retrieved chunks below assistant responses
            if message["role"] == "assistant":

                with st.expander(
                    "🔍 View Retrieved RAG Chunks"
                ):

                    retrieved = message.get(
                        "retrieved_chunks", []
                    )

                    if not retrieved:

                        st.write("No retrieved chunks available.")

                    for i, chunk in enumerate(retrieved, start=1):

                        st.markdown(
                            f"**Chunk {i}** "
                            f"(Similarity: {chunk['score']:.4f})"
                        )

                        st.code(
                            chunk["text"],
                            language="text"
                        )


# ============================================================
# 12. CHAT INPUT AND QUESTION ANSWERING
# ============================================================

if uploaded_file is not None:

    question = st.chat_input(
        "Ask a question about your PDF..."
    )

    if question:

        # Check API key
        if not api_key:

            st.warning(
                "Please enter your Groq API key in the sidebar."
            )

        else:

            # Display user question
            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            # Generate AI response
            with st.chat_message("assistant"):

                try:

                    with st.spinner(
                        "Searching your PDF and generating answer..."
                    ):

                        # Retrieve top 4 relevant chunks
                        retrieved_chunks = retrieve_chunks(
                            question=question,
                            index=st.session_state.index,
                            chunks=st.session_state.chunks,
                            model=embedding_model,
                            k=4
                        )

                        # Generate answer using Groq
                        answer = generate_answer(
                            question=question,
                            retrieved_chunks=retrieved_chunks,
                            api_key=api_key
                        )

                    # Display answer
                    st.markdown(answer)

                    # Display retrieved chunks
                    with st.expander(
                        "🔍 View Retrieved RAG Chunks"
                    ):

                        for i, chunk in enumerate(
                            retrieved_chunks,
                            start=1
                        ):

                            st.markdown(
                                f"**Chunk {i}** "
                                f"(Similarity: {chunk['score']:.4f})"
                            )

                            st.code(
                                chunk["text"],
                                language="text"
                            )

                    # Save assistant response
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "retrieved_chunks": retrieved_chunks
                    })

                except Exception as error:

                    st.error(
                        f"An error occurred: {str(error)}"
                    )
