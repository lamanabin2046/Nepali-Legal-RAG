"""
RAG Engine
Main orchestrator for the Nepal Legal RAG System
"""

from typing import List, Optional, Dict, Any
from pathlib import Path
import time
from datetime import datetime

from openai import OpenAI

from src.core.embeddings import EmbeddingGenerator
from src.core.retriever import DocumentRetriever
from src.vectorstore.chroma_store import ChromaVectorStore
from src.processors.chunker import DocumentChunker
from src.models.document import DocumentChunk
from src.models.query import Query, Response, Source
from src.utils.logger import get_logger
from config.settings import settings

logger = get_logger(__name__)


class NepalLegalRAG:
    """
    Main RAG system for Nepal legal documents
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        vector_db_path: Optional[str] = None,
        embedding_model: Optional[str] = None,
        chat_model: Optional[str] = None
    ):
        """
        Initialize the RAG system
        
        Args:
            api_key: OpenAI API key (uses settings if not provided)
            vector_db_path: Vector DB path (uses settings if not provided)
            embedding_model: Embedding model (uses settings if not provided)
            chat_model: Chat model (uses settings if not provided)
        """
        # Use settings as defaults
        self.api_key = api_key or settings.openai_api_key
        self.vector_db_path = vector_db_path or settings.vector_db_path
        self.embedding_model = embedding_model or settings.embedding_model
        self.chat_model = chat_model or settings.chat_model
        
        if not self.api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY in .env file")
        
        logger.info("Initializing Nepal Legal RAG System...")
        
        # Initialize OpenAI client
        self.client = OpenAI(api_key=self.api_key)
        
        # Initialize components
        self.embedding_generator = EmbeddingGenerator(
            api_key=self.api_key,
            model=self.embedding_model
        )
        
        self.vector_store = ChromaVectorStore(
            db_path=self.vector_db_path
        )
        
        self.retriever = DocumentRetriever(
            vector_store=self.vector_store,
            embedding_generator=self.embedding_generator
        )
        
        self.chunker = DocumentChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap
        )
        
        # Query history
        self.query_history: List[Response] = []
        
        logger.info("✅ Nepal Legal RAG System initialized successfully")
        logger.info(f"   Embedding model: {self.embedding_model}")
        logger.info(f"   Chat model: {self.chat_model}")
        logger.info(f"   Vector DB: {self.vector_db_path}")
    
    
    def add_document(
        self,
        text: str,
        document_type: str,
        title: str = "",
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Add a document to the system
        
        Args:
            text: Document text
            document_type: 'procurement' or 'constitution'
            title: Document title
            metadata: Additional metadata
        
        Returns:
            Success status
        """
        logger.info(f"Adding document: {title or 'Untitled'}")
        
        try:
            # Chunk the document
            chunks = self.chunker.chunk_document(
                text=text,
                document_type=document_type,
                metadata=metadata
            )
            
            logger.info(f"Created {len(chunks)} chunks")
            
            # Generate embeddings
            texts = [chunk.text for chunk in chunks]
            embeddings = self.embedding_generator.generate_embeddings_batch(texts)
            
            # Add to vector store
            success = self.vector_store.add_chunks(
                chunks=chunks,
                embeddings=embeddings,
                document_type=document_type
            )
            
            if success:
                logger.info(f"✅ Document added successfully: {len(chunks)} chunks indexed")
            else:
                logger.error("❌ Failed to add document to vector store")
            
            return success
            
        except Exception as e:
            logger.error(f"Error adding document: {e}")
            return False
    
    
    def query(
        self,
        question: str,
        document_type: Optional[str] = None,
        top_k: int = 5,
        use_hybrid: bool = True,
        include_citations: bool = True,
        temperature: float = 0.3
    ) -> Response:
        """
        Query the RAG system
        
        Args:
            question: User's question
            document_type: Filter by document type
            top_k: Number of sources to retrieve
            use_hybrid: Use hybrid search
            include_citations: Include citation markers
            temperature: Response temperature
        
        Returns:
            Response object with answer and sources
        """
        start_time = time.time()
        
        logger.info(f"Processing query: {question[:100]}...")
        
        try:
            # Retrieve relevant context
            if use_hybrid:
                results = self.retriever.hybrid_search(
                    query=question,
                    document_type=document_type,
                    top_k=top_k
                )
            else:
                results = self.retriever.semantic_search(
                    query=question,
                    document_type=document_type,
                    top_k=top_k
                )
            
            logger.info(f"Retrieved {len(results)} relevant chunks")
            
            # Build context and sources
            context_parts = []
            sources = []
            
            for i, result in enumerate(results):
                source_id = f"[{i+1}]"
                
                # Create source object
                source = Source(
                    id=source_id,
                    document_type=result.document_type,
                    section=result.section,
                    article=result.article_number,
                    relevance_score=result.relevance_score,
                    text=result.text
                )
                sources.append(source)
                
                # Add to context with citation
                if include_citations:
                    context_parts.append(f"{source_id} {result.text}")
                else:
                    context_parts.append(result.text)
            
            full_context = "\n\n".join(context_parts)
            
            # Generate response
            answer = self._generate_answer(
                question=question,
                context=full_context,
                temperature=temperature,
                include_citations=include_citations
            )
            
            # Calculate timing
            processing_time = time.time() - start_time
            
            # Create response object
            response = Response(
                answer=answer,
                sources=sources,
                context_used=full_context,
                num_sources=len(sources),
                processing_time=processing_time,
                query=question,
                metadata={
                    "document_type": document_type,
                    "top_k": top_k,
                    "use_hybrid": use_hybrid,
                    "temperature": temperature
                }
            )
            
            # Add to history
            self.query_history.append(response)
            
            logger.info(f"✅ Query processed in {processing_time:.2f}s")
            
            return response
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            
            # Return error response
            return Response(
                answer=f"Error processing query: {str(e)}",
                sources=[],
                query=question,
                processing_time=time.time() - start_time
            )
    
    
    def _generate_answer(
        self,
        question: str,
        context: str,
        temperature: float,
        include_citations: bool
    ) -> str:
        """
        Generate answer using OpenAI
        
        Args:
            question: User question
            context: Retrieved context
            temperature: Response temperature
            include_citations: Include citation markers
        
        Returns:
            Generated answer
        """
        # Build system prompt
        system_prompt = """You are an expert legal assistant specializing in Nepal's legal framework, particularly the Constitution of Nepal 2015 and Public Procurement Act.

Your role:
1. Provide accurate, precise answers based ONLY on the provided context
2. If the answer is not in the context, clearly state that
3. Cite specific articles, sections, or clauses when applicable
4. Explain legal concepts in clear, accessible language
5. Highlight important legal requirements, procedures, or rights

Guidelines:
- Be precise and accurate
- Use legal terminology appropriately
- Reference specific provisions
- Clarify ambiguous or complex clauses
- Note any relevant exceptions or conditions"""

        if include_citations:
            system_prompt += "\n- Include citation markers [1], [2], etc. to reference sources"
        
        # Build user prompt
        user_prompt = f"""Based on the following context from Nepal's legal documents, please answer the question.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""
        
        try:
            # Call OpenAI API
            completion = self.client.chat.completions.create(
                model=self.chat_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=temperature,
                max_tokens=settings.max_tokens
            )
            
            answer = completion.choices[0].message.content
            logger.info("Answer generated successfully")
            
            return answer
            
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return f"Error generating response: {str(e)}"
    
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get system statistics
        
        Returns:
            Statistics dictionary
        """
        proc_stats = self.vector_store.get_collection_stats("procurement")
        const_stats = self.vector_store.get_collection_stats("constitution")
        cache_stats = self.embedding_generator.get_cache_stats()
        
        return {
            "total_chunks": proc_stats.get("total_chunks", 0) + const_stats.get("total_chunks", 0),
            "procurement_chunks": proc_stats.get("total_chunks", 0),
            "constitution_chunks": const_stats.get("total_chunks", 0),
            "queries_processed": len(self.query_history),
            "embedding_cache_size": cache_stats.get("cached_embeddings", 0),
            "embedding_model": self.embedding_model,
            "chat_model": self.chat_model,
            "vector_db_path": self.vector_db_path
        }