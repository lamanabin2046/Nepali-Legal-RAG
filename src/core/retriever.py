"""
Document Retriever
Handles semantic, keyword, and hybrid search
"""

from typing import List, Optional, Dict, Any
from collections import Counter

from src.models.document import RetrievalResult
from src.vectorstore.chroma_store import ChromaVectorStore
from src.core.embeddings import EmbeddingGenerator
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DocumentRetriever:
    """
    Retrieves relevant documents using hybrid search
    """
    
    def __init__(
        self,
        vector_store: ChromaVectorStore,
        embedding_generator: EmbeddingGenerator
    ):
        """
        Initialize retriever
        
        Args:
            vector_store: Vector database instance
            embedding_generator: Embedding generator instance
        """
        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
        
        logger.info("Document retriever initialized")
    
    
    def semantic_search(
        self,
        query: str,
        document_type: Optional[str] = None,
        top_k: int = 5
    ) -> List[RetrievalResult]:
        """
        Perform semantic search using embeddings
        
        Args:
            query: Search query
            document_type: Filter by document type
            top_k: Number of results
        
        Returns:
            List of retrieval results
        """
        logger.info(f"Performing semantic search: '{query[:50]}...'")
        
        # Generate query embedding
        query_embedding = self.embedding_generator.generate_embedding(query)
        
        # Search vector store
        results = self.vector_store.semantic_search(
            query_embedding=query_embedding,
            document_type=document_type,
            top_k=top_k
        )
        
        logger.info(f"Semantic search returned {len(results)} results")
        return results
    
    
    def keyword_search(
        self,
        query: str,
        document_type: Optional[str] = None,
        top_k: int = 5
    ) -> List[RetrievalResult]:
        """
        Perform keyword-based search
        
        Args:
            query: Search query
            document_type: Filter by document type
            top_k: Number of results
        
        Returns:
            List of retrieval results
        """
        logger.info(f"Performing keyword search: '{query[:50]}...'")
        
        # Extract keywords from query
        keywords = query.lower().split()
        
        # Determine collections to search
        if document_type == "procurement":
            collections = [self.vector_store.procurement_collection]
        elif document_type == "constitution":
            collections = [self.vector_store.constitution_collection]
        else:
            collections = [
                self.vector_store.procurement_collection,
                self.vector_store.constitution_collection
            ]
        
        all_results = []
        
        for collection in collections:
            try:
                # Get all documents (simplified approach)
                results = collection.get()
                
                if results['ids']:
                    for i, doc_text in enumerate(results['documents']):
                        # Simple keyword matching
                        doc_lower = doc_text.lower()
                        score = sum(1 for keyword in keywords if keyword in doc_lower)
                        
                        if score > 0:
                            result = RetrievalResult(
                                chunk_id=results['ids'][i],
                                text=doc_text,
                                document_type=results['metadatas'][i].get('document_type', 'unknown'),
                                section=results['metadatas'][i].get('section', 'N/A'),
                                article_number=results['metadatas'][i].get('article_number', 'N/A'),
                                relevance_score=score / len(keywords),
                                metadata=results['metadatas'][i]
                            )
                            all_results.append(result)
            
            except Exception as e:
                logger.error(f"Error in keyword search: {e}")
        
        # Sort by keyword score
        all_results.sort(key=lambda x: x.relevance_score, reverse=True)
        
        logger.info(f"Keyword search returned {len(all_results[:top_k])} results")
        return all_results[:top_k]
    
    
    def hybrid_search(
        self,
        query: str,
        document_type: Optional[str] = None,
        top_k: int = 5,
        semantic_weight: float = 0.7
    ) -> List[RetrievalResult]:
        """
        Hybrid search combining semantic and keyword search
        
        Uses Reciprocal Rank Fusion (RRF) for combining results
        
        Args:
            query: Search query
            document_type: Filter by document type
            top_k: Number of results
            semantic_weight: Weight for semantic results (0-1)
        
        Returns:
            Combined and reranked results
        """
        logger.info(f"Performing hybrid search: '{query[:50]}...'")
        
        # Get results from both methods
        semantic_results = self.semantic_search(query, document_type, top_k * 2)
        keyword_results = self.keyword_search(query, document_type, top_k * 2)
        
        # Combine using Reciprocal Rank Fusion
        combined = self._reciprocal_rank_fusion(
            semantic_results,
            keyword_results,
            semantic_weight
        )
        
        logger.info(f"Hybrid search returned {len(combined[:top_k])} results")
        return combined[:top_k]
    
    
    def _reciprocal_rank_fusion(
        self,
        semantic_results: List[RetrievalResult],
        keyword_results: List[RetrievalResult],
        semantic_weight: float
    ) -> List[RetrievalResult]:
        """
        Combine results using Reciprocal Rank Fusion
        
        Args:
            semantic_results: Results from semantic search
            keyword_results: Results from keyword search
            semantic_weight: Weight for semantic results
        
        Returns:
            Combined and reranked results
        """
        # RRF constant
        K = 60
        
        # Create score dictionary
        combined_scores: Dict[str, Dict[str, Any]] = {}
        
        # Add semantic scores
        keyword_weight = 1 - semantic_weight
        
        for rank, result in enumerate(semantic_results):
            chunk_id = result.chunk_id
            rrf_score = 1 / (rank + K)
            
            combined_scores[chunk_id] = {
                'semantic_score': rrf_score * semantic_weight,
                'keyword_score': 0.0,
                'result': result
            }
        
        # Add keyword scores
        for rank, result in enumerate(keyword_results):
            chunk_id = result.chunk_id
            rrf_score = 1 / (rank + K)
            
            if chunk_id in combined_scores:
                combined_scores[chunk_id]['keyword_score'] = rrf_score * keyword_weight
            else:
                combined_scores[chunk_id] = {
                    'semantic_score': 0.0,
                    'keyword_score': rrf_score * keyword_weight,
                    'result': result
                }
        
        # Calculate final scores and create results
        final_results = []
        
        for chunk_id, scores in combined_scores.items():
            final_score = scores['semantic_score'] + scores['keyword_score']
            result = scores['result']
            
            # Update relevance score with combined score
            result.relevance_score = final_score
            final_results.append(result)
        
        # Sort by combined score
        final_results.sort(key=lambda x: x.relevance_score, reverse=True)
        
        return final_results