# Smart Study Assistant

> Upload your handwritten or printed notes, extract text using Computer Vision, and ask AI-powered questions about your own notes using RAG.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10-5C3EE8?logo=opencv)
![Streamlit](https://img.shields.io/badge/Streamlit-1.39-FF4B4B?logo=streamlit)
![AWS](https://img.shields.io/badge/AWS_S3-Cloud_Storage-FF9900?logo=amazonaws)

## 🏗️ Architecture

```
📱 Streamlit Frontend (Upload, View, Chat)
         │
         ▼
🔌 FastAPI REST API
    ├── /upload  → OpenCV preprocessing → OCR → extracted text
    ├── /index   → chunk text → embed → FAISS vector store
    ├── /ask     → RAG retrieval → LLM answer with sources
    └── /documents → list all uploaded documents
         │
         ▼
☁️ AWS S3 (image storage) + FAISS (vector search)
```

## Quick Start

### Prerequisites

- Python 3.10+
- Tesseract OCR — [Installation Guide](https://github.com/tesseract-ocr/tesseract#installing-tesseract)
- OpenAI API Key — [Get one here](https://platform.openai.com/api-keys)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/shuxi/smart-study-assistant.git
cd smart-study-assistant

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
copy .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### Running the App

```bash
# Terminal 1: Start the API server
uvicorn app.main:app --reload --port 8000

# Terminal 2: Start the Streamlit frontend
streamlit run streamlit_app/app.py
```

Then open:
- **Frontend**: http://localhost:8501
- **API Docs**: http://localhost:8000/docs

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Frontend | Streamlit | Upload UI, text viewer, chat interface |
| Backend | FastAPI | REST API with auto-generated docs |
| Computer Vision | OpenCV + Tesseract | Image preprocessing & OCR |
| RAG Pipeline | LangChain + FAISS + OpenAI | Intelligent Q&A over your notes |
| Cloud Storage | AWS S3 | Scalable image/document storage |
| Containerization | Docker | Reproducible deployment |
| CI/CD | GitHub Actions | Automated testing |

## 📁 Project Structure

```
smart-study-assistant/
├── app/
│   ├── main.py              # FastAPI application entry
│   ├── config.py             # Centralized configuration
│   ├── cv/                   # Computer Vision pipeline
│   │   ├── preprocessing.py  # OpenCV image processing
│   │   └── ocr.py            # OCR text extraction
│   ├── rag/                  # RAG pipeline
│   │   ├── chunker.py        # Text splitting
│   │   ├── embeddings.py     # Embedding generation
│   │   ├── vectorstore.py    # FAISS vector store
│   │   └── qa_chain.py       # Question answering
│   ├── storage/
│   │   └── s3.py             # AWS S3 integration
│   ├── api/
│   │   └── routes.py         # API endpoint definitions
│   └── models/
│       └── schemas.py        # Pydantic data models
├── streamlit_app/
│   ├── app.py                # Streamlit frontend
│   └── components/           # Reusable UI components
├── tests/                    # Test suite
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .github/workflows/ci.yml
```

## 🧪 Running Tests

```bash
python -m pytest tests/ -v
```

## 📝 License

MIT License — feel free to use this project as a portfolio piece or learning resource.
