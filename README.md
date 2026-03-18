# ⚖️ Nepal Legal RAG System

Production-ready Retrieval-Augmented Generation system for Nepal's legal documents.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set API Key

Create `.env` file:
```bash
OPENAI_API_KEY=your-api-key-here
```

### 3. Run Web Interface
```bash
streamlit run ui/streamlit_app.py
```

## 📁 Project Structure
```
nepal-legal-rag/
├── config/              # Configuration files
├── src/
│   ├── core/           # Core RAG engine
│   ├── processors/     # Document processors
│   ├── vectorstore/    # Vector database
│   ├── models/         # Data models
│   └── utils/          # Utilities
├── data/               # Data storage
├── ui/                 # Web interface
├── tests/              # Tests
└── scripts/            # Helper scripts
```

## 📖 Usage

### Web Interface
```bash
streamlit run ui/streamlit_app.py
```

### Command Line - Ingest Documents
```bash
python scripts/ingest_docs.py path/to/document.pdf --type procurement
```

### Python API
```python
from src.core.rag_engine import NepalLegalRAG

# Initialize
rag = NepalLegalRAG()

# Query
result = rag.query("What is public procurement?")
print(result.answer)
```

## 🎯 Features

- ✅ Advanced hybrid search (semantic + keyword)
- ✅ Legal document chunking
- ✅ Citation tracking
- ✅ OpenAI integration
- ✅ Web interface
- ✅ Bulk document upload
- ✅ Production-ready architecture

## 📝 License

MIT License
```

**Save this file.**

---

## ✅ COMPLETE SYSTEM READY!

Congratulations! You now have a **complete production-level RAG system**!

### **Final Structure:**
```
nepal-legal-rag/
├── .env                           ✅
├── .env.example                   ✅
├── .gitignore                     ✅
├── requirements.txt               ✅
├── README.md                      ✅
├── config/
│   ├── __init__.py               ✅
│   └── settings.py               ✅
├── src/
│   ├── __init__.py               ✅
│   ├── core/
│   │   ├── __init__.py           ✅
│   │   ├── embeddings.py         ✅
│   │   ├── retriever.py          ✅
│   │   └── rag_engine.py         ✅
│   ├── processors/
│   │   ├── __init__.py           ✅
│   │   ├── chunker.py            ✅
│   │   ├── pdf_processor.py      ✅
│   │   ├── docx_processor.py     ✅
│   │   └── text_processor.py     ✅
│   ├── vectorstore/
│   │   ├── __init__.py           ✅
│   │   └── chroma_store.py       ✅
│   ├── models/
│   │   ├── __init__.py           ✅
│   │   ├── document.py           ✅
│   │   └── query.py              ✅
│   └── utils/
│       └── logger.py             ✅
├── data/
│   ├── raw/                      ✅
│   └── vectorstore/              ✅
├── ui/
│   └── streamlit_app.py          ✅
├── scripts/
│   └── ingest_docs.py            ✅
├── tests/                         ✅
└── logs/                          ✅