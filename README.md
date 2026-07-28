# 📄 Conversational PDF RAG Chatbot

An LLM-powered Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask questions in natural language. The chatbot retrieves relevant document context using semantic search and generates accurate, context-aware responses with Groq LLMs.

## 🚀 Live Demo

🔗 https://pdfragchatbot-kmofnba4eknjrt9lchctzr.streamlit.app/

## 📂 GitHub Repository

🔗 https://github.com/PankajPratihar/PDF_RAG_Chatbot

---

## ✨ Features

- 📄 Upload and chat with any PDF document
- 🤖 Powered by Groq Llama models
- 🔍 Retrieval-Augmented Generation (RAG)
- 🧠 Conversation memory for follow-up questions
- 📚 Semantic search using HuggingFace embeddings
- ⚡ Chroma vector database for document retrieval
- 🎨 Modern Streamlit UI
- 📱 Responsive and interactive interface

---

## 🛠️ Tech Stack

- Python
- Streamlit
- LangChain
- Groq API
- HuggingFace Embeddings
- ChromaDB
- PyPDFLoader
- Recursive Character Text Splitter

---

## 📦 Installation

### Clone the repository

```bash
git clone https://github.com/PankajPratihar/PDF_RAG_Chatbot.git
cd PDF_RAG_Chatbot
```

### Create a virtual environment

```bash
python -m venv venv
```

### Activate the virtual environment

Windows

```bash
venv\Scripts\activate
```

Linux / macOS

```bash
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Environment Variables

Create a `.env` file.

```text
GROQ_API_KEY=your_groq_api_key
```

---

## ▶️ Run the Application

```bash
streamlit run rag_pdf3.py
```

---

## 📁 Project Structure

```
PDF_RAG_Chatbot/
│
├── rag_pdf3.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
└── assets/
```

---

## 📷 Screenshots

Add screenshots here after deployment.

Example:

- Home Page
- PDF Upload
- Chat Interface

---

## 💡 How It Works

1. Upload a PDF document.
2. The document is split into chunks.
3. HuggingFace Embeddings convert text into vectors.
4. Chroma stores the vectors.
5. Relevant chunks are retrieved based on the user's question.
6. Groq Llama generates an answer using the retrieved context.
7. Chat history is maintained for conversational interactions.

---

## 📌 Future Improvements

- Support multiple PDFs
- Citation highlighting
- Source page references
- PDF summarization
- Export chat history
- Authentication
- Persistent vector database

---

## 👨‍💻 Author

**Pankaj Pratihar**

B.Tech, Metallurgical and Materials Engineering  
National Institute of Technology Rourkela

GitHub:
https://github.com/PankajPratihar

LinkedIn:
(Add your LinkedIn profile)

---

## ⭐ If you found this project useful, consider giving it a star!
