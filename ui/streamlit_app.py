"""
Streamlit Web Interface
User-friendly web app for Nepal Legal RAG System
"""

import streamlit as st
import sys
from pathlib import Path
from datetime import datetime
import time

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.rag_engine import NepalLegalRAG
from src.processors.pdf_processor import PDFProcessor
from src.processors.docx_processor import DOCXProcessor
from src.processors.text_processor import TextProcessor
from config.settings import settings


# Page configuration
st.set_page_config(
    page_title="Nepal Legal RAG System",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .source-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .metric-card {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    .stButton>button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = None
if 'initialized' not in st.session_state:
    st.session_state.initialized = False
if 'query_history' not in st.session_state:
    st.session_state.query_history = []


def initialize_system():
    """Initialize the RAG system"""
    try:
        with st.spinner("🚀 Initializing RAG system..."):
            rag = NepalLegalRAG()
            st.session_state.rag_system = rag
            st.session_state.initialized = True
            return True
    except Exception as e:
        st.error(f"❌ Error initializing system: {e}")
        st.error("Make sure OPENAI_API_KEY is set in .env file")
        return False


def process_uploaded_file(uploaded_file, doc_type: str, doc_title: str):
    """Process an uploaded file"""
    
    # Save to temp location
    temp_dir = Path("./data/temp")
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    temp_path = temp_dir / uploaded_file.name
    
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    # Extract text based on file type
    ext = Path(uploaded_file.name).suffix.lower()
    text = None
    
    with st.spinner(f"📄 Processing {uploaded_file.name}..."):
        if ext == '.pdf':
            processor = PDFProcessor()
            text = processor.extract_text(str(temp_path))
        elif ext == '.docx':
            processor = DOCXProcessor()
            text = processor.extract_text(str(temp_path))
        elif ext in ['.txt', '.md']:
            processor = TextProcessor()
            text = processor.extract_text(str(temp_path))
    
    # Clean up temp file
    temp_path.unlink()
    
    if not text:
        st.error(f"❌ Failed to extract text from {uploaded_file.name}")
        return False
    
    # Add to RAG system
    title = doc_title if doc_title else uploaded_file.name
    
    with st.spinner(f"🔄 Indexing document..."):
        success = st.session_state.rag_system.add_document(
            text=text,
            document_type=doc_type,
            title=title
        )
    
    if success:
        st.success(f"✅ Successfully processed: {uploaded_file.name}")
        return True
    else:
        st.error(f"❌ Failed to process: {uploaded_file.name}")
        return False


def main():
    """Main application"""
    
    # Header
    st.markdown('<div class="main-header">⚖️ Nepal Legal RAG System</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Advanced AI-powered search for Nepal\'s Procurement Law & Constitution</div>',
        unsafe_allow_html=True
    )
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Check if API key is set
        api_key_set = bool(settings.openai_api_key)
        
        if api_key_set:
            st.success("✅ OpenAI API Key configured")
        else:
            st.error("❌ OpenAI API Key not found")
            st.info("Set OPENAI_API_KEY in .env file")
        
        # Initialize button
        if not st.session_state.initialized:
            if st.button("🚀 Initialize System", type="primary", disabled=not api_key_set):
                if initialize_system():
                    st.rerun()
        else:
            st.success("🟢 System Active")
        
        st.divider()
        
        # System statistics
        if st.session_state.initialized:
            st.header("📊 System Statistics")
            
            stats = st.session_state.rag_system.get_statistics()
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total Chunks", stats['total_chunks'])
                st.metric("Queries", stats['queries_processed'])
            with col2:
                st.metric("Procurement", stats['procurement_chunks'])
                st.metric("Constitution", stats['constitution_chunks'])
        
        st.divider()
        
        # Document upload
        if st.session_state.initialized:
            st.header("📤 Upload Document")
            
            uploaded_file = st.file_uploader(
                "Choose a file",
                type=['pdf', 'docx', 'txt'],
                help="Upload PDF, DOCX, or TXT files"
            )
            
            doc_type = st.selectbox(
                "Document Type",
                options=["procurement", "constitution"],
                format_func=lambda x: x.title()
            )
            
            doc_title = st.text_input(
                "Title (optional)",
                help="Leave empty to use filename"
            )
            
            if st.button("📤 Upload & Process", type="primary"):
                if uploaded_file:
                    process_uploaded_file(uploaded_file, doc_type, doc_title)
                    st.rerun()
                else:
                    st.warning("Please upload a file first")
    
    # Main content
    if not st.session_state.initialized:
        st.info("👈 Please initialize the system using the sidebar")
        
        # Quick start guide
        with st.expander("📖 Quick Start Guide", expanded=True):
            st.markdown("""
            ### Getting Started
            
            1. **Set OpenAI API Key**
               - Create `.env` file in project root
               - Add: `OPENAI_API_KEY=your-key-here`
            
            2. **Initialize System**
               - Click "Initialize System" in sidebar
            
            3. **Upload Documents**
               - Upload legal documents (PDF, DOCX, TXT)
               - Select document type
               - Process
            
            4. **Start Querying**
               - Ask questions in natural language
               - Get AI-powered answers with citations
            
            ### Example Questions
            - What is the procurement threshold for goods?
            - Explain fundamental rights in Nepal's constitution
            - What are the requirements for bidding documents?
            - Who can file a case in the Supreme Court?
            """)
        
        return
    
    # Query interface
    st.header("🔍 Search Legal Documents")
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs(["💬 Query", "📚 History", "📊 Analytics"])
    
    with tab1:
        # Query input
        question = st.text_area(
            "Ask your question",
            height=100,
            placeholder="e.g., What are the procurement thresholds for government agencies?"
        )
        
        # Query options
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            doc_filter = st.selectbox(
                "Document Filter",
                options=["both", "procurement", "constitution"],
                format_func=lambda x: x.title() if x != "both" else "Both"
            )
        
        with col2:
            num_sources = st.slider(
                "Number of Sources",
                min_value=3,
                max_value=10,
                value=5
            )
        
        with col3:
            use_hybrid = st.checkbox(
                "Hybrid Search",
                value=True,
                help="Combine semantic and keyword search"
            )
        
        with col4:
            temperature = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=1.0,
                value=0.3,
                step=0.1,
                help="Lower = more factual"
            )
        
        # Search button
        if st.button("🔎 Search", type="primary"):
            if not question.strip():
                st.warning("Please enter a question")
            else:
                # Execute query
                doc_type = None if doc_filter == "both" else doc_filter
                
                with st.spinner("🔍 Searching legal documents..."):
                    start_time = time.time()
                    
                    result = st.session_state.rag_system.query(
                        question=question,
                        document_type=doc_type,
                        top_k=num_sources,
                        use_hybrid=use_hybrid,
                        temperature=temperature
                    )
                    
                    elapsed = time.time() - start_time
                
                # Display answer
                st.subheader("💡 Answer")
                st.markdown(result.answer)
                
                # Display sources
                st.subheader("📚 Sources")
                for source in result.sources:
                    with st.expander(
                        f"{source.id} {source.document_type.title()} - Section {source.section}",
                        expanded=False
                    ):
                        st.write(f"**Article/Section:** {source.article}")
                        st.write(f"**Relevance Score:** {source.relevance_score:.3f}")
                        if source.text:
                            st.write("**Text:**")
                            st.write(source.text[:500] + "..." if len(source.text) > 500 else source.text)
                
                # Display metadata
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Processing Time", f"{elapsed:.2f}s")
                with col2:
                    st.metric("Sources Used", result.num_sources)
                with col3:
                    st.metric("Search Type", "Hybrid" if use_hybrid else "Semantic")
                
                # Add to history
                st.session_state.query_history.append({
                    'question': question,
                    'answer': result.answer,
                    'num_sources': result.num_sources,
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                })
    
    with tab2:
        st.subheader("📚 Query History")
        
        if not st.session_state.query_history:
            st.info("No queries yet. Start searching to build your history!")
        else:
            for i, query in enumerate(reversed(st.session_state.query_history)):
                with st.expander(f"❓ {query['question'][:100]}...", expanded=(i==0)):
                    st.write(f"**Question:** {query['question']}")
                    st.write(f"**Answer:** {query['answer']}")
                    st.write(f"**Sources:** {query['num_sources']}")
                    st.write(f"**Time:** {query['timestamp']}")
    
    with tab3:
        st.subheader("📊 System Analytics")
        
        stats = st.session_state.rag_system.get_statistics()
        
        # Display metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Chunks", stats['total_chunks'])
        with col2:
            st.metric("Procurement", stats['procurement_chunks'])
        with col3:
            st.metric("Constitution", stats['constitution_chunks'])
        with col4:
            st.metric("Total Queries", stats['queries_processed'])
        
        st.divider()
        
        # Model information
        st.write("**Model Configuration:**")
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"- Embedding Model: `{stats['embedding_model']}`")
            st.write(f"- Chat Model: `{stats['chat_model']}`")
        with col2:
            st.write(f"- Cache Size: {stats['embedding_cache_size']} embeddings")
            st.write(f"- Database: `{stats['vector_db_path']}`")


if __name__ == "__main__":
    main()