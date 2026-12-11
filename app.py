
import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from io import BytesIO
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

st.set_page_config(page_title="PDF Buddy", page_icon="📚")

st.title("📚 PDF Buddy")
st.write("Upload your PDF and ask any questions about it!")

# Loading the model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Reading the uploaded PDF
def read_pdf(pdf):

    reader = PdfReader(BytesIO(pdf.getvalue()))

    pages = []

    for i, page in enumerate(reader.pages):

        text = page.extract_text()

        if text:
            pages.append({
                "page": i + 1,
                "text": text
            })

    return pages


# Splitting PDF text into small chunks
def split_text(pages):

    chunks = []

    for page in pages:

        words = page["text"].split()

        for i in range(0, len(words), 120):

            text = " ".join(words[i:i + 150])

            if text.strip():
                chunks.append({
                    "text": text,
                    "page": page["page"]
                })

    return chunks


# Creating embeddings for PDF text
def get_embeddings(chunks):

    texts = []

    for chunk in chunks:
        texts.append(chunk["text"])

    embeddings = model.encode(texts)

    return embeddings


# Finding the related text for the question
def search_pdf(question):

    question_embedding = model.encode([question])

    scores = cosine_similarity(
        question_embedding,
        st.session_state.embeddings
    )[0]

    best = scores.argsort()[::-1][:4]

    result = []

    for i in best:
        result.append(st.session_state.chunks[i])

    return result


# Generating an answer using Groq
def get_answer(question, context):

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("Please add GROQ_API_KEY in your .env file")

    client = Groq(api_key=api_key)

    pdf_text = ""

    for item in context:
        pdf_text += f"\nPage {item['page']}: {item['text']}\n"

    messages = [
        {
            "role": "system",
            "content": """
            You are a friendly PDF assistant.
            Answer questions using the given PDF content only.
            Explain everything in simple English.
            If the answer is not available in the PDF,
            tell the user that you could not find it.
            Do not make up answers.
            Mention page numbers when possible.
            """
        }
    ]

    messages.extend(st.session_state.history[-6:])

    messages.append({
        "role": "user",
        "content": f"""
        PDF CONTENT:
        {pdf_text}

        QUESTION:
        {question}
        """
    })

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages,
        temperature=0.3,
        max_completion_tokens=1024
    )

    return response.choices[0].message.content


# Uploading the PDF
pdf = st.file_uploader("Upload your PDF", type=["pdf"])


if pdf is not None:

    # Checking whether a new PDF is uploaded
    pdf_data = pdf.getvalue()

    if st.session_state.get("pdf_data") != pdf_data:

        with st.spinner("Reading your PDF..."):

            try:
                pages = read_pdf(pdf)

                if not pages:
                    st.warning("No readable text found in this PDF.")
                    st.stop()

                chunks = split_text(pages)

                if not chunks:
                    st.warning("No text chunks found.")
                    st.stop()

                embeddings = get_embeddings(chunks)

                st.session_state.pdf_data = pdf_data
                st.session_state.chunks = chunks
                st.session_state.embeddings = embeddings
                st.session_state.history = []
                st.session_state.messages = []

                st.success("PDF uploaded successfully! 🎉")

            except Exception as e:
                st.error(f"Error reading PDF: {e}")
                st.stop()


# Chatting with the PDF
if st.session_state.get("pdf_data") is not None:

    st.write("You can now ask questions about your PDF!")

    for msg in st.session_state.messages:

        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    question = st.chat_input("Ask something about your PDF...")

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):

            with st.spinner("Finding your answer..."):

                try:
                    context = search_pdf(question)

                    answer = get_answer(question, context)

                    st.write(answer)

                    pages = sorted(set(
                        item["page"] for item in context
                    ))

                    st.caption(
                        "Related pages: " + ", ".join(map(str, pages))
                    )

                    st.session_state.history.append({
                        "role": "user",
                        "content": question
                    })

                    st.session_state.history.append({
                        "role": "assistant",
                        "content": answer
                    })

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:
                    st.error(f"Error: {e}")

else:
    st.info("Please upload a PDF to start chatting! 📄")