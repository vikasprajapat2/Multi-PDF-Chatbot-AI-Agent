# 🤖 Multi-PDF Chatbot AI Agent

An intelligent PDF chatbot that allows you to upload multiple PDF documents and ask questions about their content. The AI will analyze your documents and provide accurate answers based on the information within them.

## 🌟 Features

- **Multi-PDF Support**: Upload and process multiple PDF documents simultaneously
- **Intelligent Q&A**: Ask questions in natural language and get contextual answers
- **Chat History**: Keep track of your conversation history
- **Clean Interface**: User-friendly Streamlit web interface
- **Vector Search**: Uses FAISS for efficient semantic search
- **Google Gemini Integration**: Powered by Google's Gemini AI for intelligent responses

## 🛠️ Technologies Used

- **Streamlit** - Web interface
- **LangChain** - Document processing and AI orchestration
- **FAISS** - Vector database for semantic search
- **HuggingFace Embeddings** - Text embeddings for semantic understanding
- **Google Gemini AI** - Language model for generating responses
- **PyPDF2** - PDF text extraction

## 🚀 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/pdf-chatbot.git
   cd pdf-chatbot
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**
   - Windows: `venv\Scripts\activate`
   - macOS/Linux: `source venv/bin/activate`

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Set up environment variables**
   Create a `.env` file in the root directory and add your Google API key:
   ```
   GOOGLE_API_KEY=your_google_api_key_here
   ```

## 🔑 Getting API Keys

### Google Gemini API Key
1. Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Sign in with your Google account
3. Create a new API key
4. Copy the key and add it to your `.env` file

## 💻 Usage

1. **Start the application**
   ```bash
   streamlit run app.py
   ```

2. **Open your browser** and navigate to `http://localhost:8501`

3. **Upload PDF files** using the file uploader

4. **Ask questions** about your documents in the text input field

5. **View responses** and chat history below

## 📖 Example Questions

- "What are the main topics covered in this document?"
- "Summarize the key findings"
- "What does the author say about [specific topic]?"
- "Explain [concept] mentioned in the document"

## 🔧 Configuration

You can customize the application by modifying these parameters in `app.py`:

- `chunk_size`: Size of text chunks for processing (default: 1000)
- `chunk_overlap`: Overlap between chunks (default: 200)
- `k`: Number of similar documents to retrieve (default: 3)

## 📁 Project Structure

```
pdf-chatbot/
│
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── .env                  # Environment variables (not in git)
├── .gitignore           # Git ignore file
├── README.md            # This file
└── venv/                # Virtual environment (not in git)
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## ⚠️ Important Notes

- Keep your API keys secure and never commit them to version control
- The application processes PDFs locally - no data is sent to external services except for AI processing
- Large PDFs may take longer to process initially
- Ensure you have sufficient disk space for the vector database

## 🛠️ Troubleshooting

### Common Issues

1. **"No module named" errors**: Make sure you've activated your virtual environment and installed requirements
2. **API key errors**: Verify your `.env` file has the correct API key
3. **PDF processing errors**: Ensure your PDF files are text-based (not scanned images)
4. **Memory issues**: For very large PDFs, consider splitting them into smaller files

### Performance Tips

- For better performance with large documents, consider reducing `chunk_size`
- Close the application when not in use to free up memory
- Use PDFs with clear, extractable text for best results

## 🙏 Acknowledgments

- [Streamlit](https://streamlit.io/) for the amazing web framework
- [LangChain](https://langchain.readthedocs.io/) for document processing capabilities
- [Google](https://ai.google.dev/) for the Gemini AI API
- [HuggingFace](https://huggingface.co/) for the embeddings model

---

**Made with ❤️ for document analysis and AI-powered conversations**
