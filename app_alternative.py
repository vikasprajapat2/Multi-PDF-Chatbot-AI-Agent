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
            texts.append(pdf_text)
    
    if not texts:
        return []
    
    full_text = " ".join(texts)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,  # Smaller chunks
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_text(full_text)
    
    # Very strict filtering
    valid_chunks = []
    for chunk in chunks:
        if (chunk and 
            isinstance(chunk, str) and 
            chunk.strip() and 
            len(chunk.strip()) >= 20):  # At least 20 characters
            
            # Clean and normalize the chunk
            clean_chunk = chunk.strip()
            # Remove any special characters that might cause issues
            clean_chunk = ''.join(char for char in clean_chunk if ord(char) < 127 or char.isspace())
            clean_chunk = ' '.join(clean_chunk.split())  # Normalize whitespace
            
            if len(clean_chunk) >= 20:
                valid_chunks.append(clean_chunk)
    
    return valid_chunks

# Create vector store with alternative approach
def create_vector_store(chunks):
    if not chunks:
        st.error("No valid text chunks found in the uploaded PDFs.")
        return None
    
    st.write(f"Processing {len(chunks)} text chunks...")
    
    # Try different embedding models
    embedding_models = [
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/all-mpnet-base-v2",
        "sentence-transformers/paraphrase-MiniLM-L6-v2"
    ]
    
    for model_name in embedding_models:
        try:
            st.write(f"Trying embedding model: {model_name}")
            
            # Create embeddings with explicit parameters
            embeddings = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            
            # Test with a simple string first
            test_result = embeddings.embed_documents(["Hello world"])
            st.write(f"✅ Model {model_name} is working")
            
            # Process chunks in smaller batches
            batch_size = 10
            all_embeddings = []
            
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i:i+batch_size]
                st.write(f"Processing batch {i//batch_size + 1} of {(len(chunks)-1)//batch_size + 1}")
                
                # Ensure all items in batch are proper strings
                clean_batch = []
                for item in batch:
                    if isinstance(item, str) and len(item.strip()) > 0:
                        clean_batch.append(item.strip())
                
                if clean_batch:
                    try:
                        batch_embeddings = embeddings.embed_documents(clean_batch)
                        all_embeddings.extend(batch_embeddings)
                    except Exception as batch_error:
                        st.warning(f"Error processing batch: {batch_error}")
                        continue
            
            # Create vector store using FAISS directly
            if all_embeddings:
                import numpy as np
                from langchain.docstore import InMemoryDocstore
                from langchain.schema import Document
                import faiss
                
                # Convert to numpy array
                embedding_array = np.array(all_embeddings).astype('float32')
                
                # Create FAISS index
                dimension = embedding_array.shape[1]
                index = faiss.IndexFlatL2(dimension)
                index.add(embedding_array)
                
                # Create documents
                documents = [Document(page_content=chunk) for chunk in chunks[:len(all_embeddings)]]
                
                # Create docstore
                docstore = InMemoryDocstore({str(i): doc for i, doc in enumerate(documents)})
                
                # Create index to docstore mapping
                index_to_docstore_id = {i: str(i) for i in range(len(documents))}
                
                # Create FAISS vector store
                vector_store = FAISS(
                    embedding_function=embeddings.embed_query,
                    index=index,
                    docstore=docstore,
                    index_to_docstore_id=index_to_docstore_id
                )
                
                st.write(f"✅ Vector store created successfully with {len(documents)} documents")
                return vector_store
            
        except Exception as e:
            st.warning(f"Failed with model {model_name}: {str(e)}")
            continue
    
    st.error("Failed to create vector store with any embedding model")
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
st.title("Multi-PDF Chatbot AI Agent (Alternative)")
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
