import os
import streamlit as st
import PyPDF2
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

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
        pdf_text = extract_text_from_pdf(pdf)
        if pdf_text and pdf_text.strip():
            # Clean the PDF text of problematic Unicode characters
            try:
                # Remove surrogate characters and other problematic Unicode
                clean_text = pdf_text.encode('utf-8', errors='ignore').decode('utf-8')
                clean_text = ''.join(char for char in clean_text if ord(char) < 65536)
                texts.append(clean_text)
            except Exception:
                # If cleaning fails, try to use original text
                texts.append(pdf_text)
    
    if not texts:
        return []
    
    full_text = " ".join(texts)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_text(full_text)
    
    # Filter out empty chunks and ensure all chunks are strings
    valid_chunks = []
    for chunk in chunks:
        if chunk and isinstance(chunk, str) and chunk.strip():
            # Additional cleaning for each chunk
            clean_chunk = chunk.strip()
            try:
                # Ensure UTF-8 compatibility
                clean_chunk = clean_chunk.encode('utf-8', errors='ignore').decode('utf-8')
                valid_chunks.append(clean_chunk)
            except Exception:
                # Skip chunks that can't be properly encoded
                continue
    
    return valid_chunks

# Create vector store
def create_vector_store(chunks):
    if not chunks:
        st.error("No valid text chunks found in the uploaded PDFs.")
        return None
    
    # Thorough chunk validation and cleaning
    valid_chunks = []
    for i, chunk in enumerate(chunks):
        if chunk is None:
            continue
            
        # Convert to string if not already
        try:
            chunk_str = str(chunk).strip()
        except Exception:
            continue
            
        # Check if chunk is meaningful (not just whitespace, not empty)
        if chunk_str and len(chunk_str) > 10:  # At least 10 characters
            # Clean the chunk - remove extra whitespace, normalize line breaks
            cleaned_chunk = ' '.join(chunk_str.split())
            
            # Remove problematic Unicode characters (surrogates, etc.)
            try:
                # Encode to UTF-8 and decode back to catch problematic characters
                cleaned_chunk = cleaned_chunk.encode('utf-8', errors='ignore').decode('utf-8')
                # Remove any remaining problematic characters
                cleaned_chunk = ''.join(char for char in cleaned_chunk if ord(char) < 65536)
                
                valid_chunks.append(cleaned_chunk)
                
            except Exception:
                continue
    
    if not valid_chunks:
        st.error("No valid text chunks after filtering.")
        return None
    
    # Create embeddings and vector store
    try:
        with st.spinner("Processing document and creating AI knowledge base..."):
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            vector_store = FAISS.from_texts(valid_chunks, embeddings)
        return vector_store
        
    except Exception as e:
        st.error(f"Error creating vector store: {str(e)}")
        return None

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
    
    if chunks:
        vector_store = create_vector_store(chunks)
        if vector_store is not None:
            st.session_state['vector_store'] = vector_store
            st.success("PDFs processed successfully!")
        else:
            st.error("Failed to create vector store from the uploaded PDFs.")
    else:
        st.error("No text could be extracted from the uploaded PDFs.")

if 'vector_store' in st.session_state and st.session_state['vector_store'] is not None:
    question = st.text_input("Ask a question:")
    if question:
        with st.spinner("Thinking..."):
            try:
                answer = query_documents(st.session_state['vector_store'], question)
                # Initialize and append to chat history
                if 'chat_history' not in st.session_state:
                    st.session_state['chat_history'] = []
                st.session_state['chat_history'].append((question, answer))
                st.write("**Answer:**", answer)
            except Exception as e:
                st.error(f"Error processing your question: {str(e)}")
    
    # Display chat history
    st.subheader("Chat History")
    if 'chat_history' in st.session_state:
        for q, a in st.session_state['chat_history']:
            st.write(f"**Q**: {q}\n**A**: {a}")
