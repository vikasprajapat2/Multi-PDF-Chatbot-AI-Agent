import os
import streamlit as st
import PyPDF2
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import GooglePalm
import google.generativeai as genai

# Configure API key
os.environ["GOOGLE_API_KEY"] = "AIzaSyA1SucLqY9wEwCIEA6Yf_f1AlWGMO7d-AE"  # Replace with your key
genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

# Extract text from PDF
def extract_text_from_pdf(pdf_file):
    pdf_reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

# Process multiple PDFs
def process_pdfs(pdf_files):
    texts = []
    for pdf in pdf_files:
        texts.append(extract_text_from_pdf(pdf))
    full_text = " ".join(texts)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_text(full_text)
    return chunks

# Create vector store
def create_vector_store(chunks):
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(chunks, embeddings)
    return vector_store

# Query documents
def query_documents(vector_store, question):
    docs = vector_store.similarity_search(question, k=3)
    context = "\n\n".join([doc.page_content for doc in docs])
    model = genai.GenerativeModel('gemini-1.5-flash')
    prompt = f"Use this context to answer: {context}\nQuestion: {question}\nAnswer:"
    response = model.generate_content(prompt)
    return response.text

# Streamlit UI
st.title("Multi-PDF Chatbot AI Agent")
uploaded_files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
if uploaded_files:
    st.write("Processing PDFs...")
    chunks = process_pdfs(uploaded_files)
    vector_store = create_vector_store(chunks)
    st.session_state['vector_store'] = vector_store
    st.success("PDFs processed!")
if 'vector_store' in st.session_state:
    question = st.text_input("Ask a question:")
    if question:
        with st.spinner("Thinking..."):
            answer = query_documents(st.session_state['vector_store'], question)
            st.write("**Answer:**", answer)
