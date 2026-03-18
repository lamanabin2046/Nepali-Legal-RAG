"""
ChromaDB Vector Store Implementation
Handles vector database operations
"""

from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings
from pathlib import Path

from src.models.document import DocumentChunk, RetrievalResult
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ChromaVectorStore:
    """
    ChromaDB vector store for legal documents
    """
    
    def __init__(self, db_path: str):
        """
        Initialize ChromaDB vector store
        
        Args:
            db_path: Path to store the database
        """
        self.db_path = Path(db_path)
        self.db_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initializing ChromaDB at: {db_path}")
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=str(self.db_path),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Create or get collections
        self.procurement_collection = self.client.get_or_create_collection(
            name="nepal_procurement_law",
            metadata={"description": "Nepal Public Procurement Act and Regulations"}
        )
        
        self.constitution_collection = self.client.get_or_create_collection(
            name="nepal_constitution",
            metadata={"description": "Constitution of Nepal 2015"}
        )
        
        logger.info("✅ ChromaDB initialized successfully")
    
    
    def add_chunks(
        self,
        chunks: List[DocumentChunk],
        embeddings: List[List[float]],
        document_type: str
    ) -> bool:
        """
        Add document chunks to vector store
        
        Args:
            chunks: List of document chunks
            embeddings: List of embeddings for each chunk
            document_type: 'procurement' or 'constitution'
        
        Returns:
            Success status
        """
        try:
            # Select collection
            collection = (
                self.procurement_collection if document_type == "procurement"
                else self.constitution_collection
            )
            
            # Prepare data
            ids = [chunk.chunk_id for chunk in chunks]
            documents = [chunk.text for chunk in chunks]
            metadatas = [
                {
                    "document_type": chunk.document_type,
                    "section": chunk.section,
                    "article_number": chunk.article_number,
                    "chunk_index": chunk.chunk_index,
                    "token_count": chunk.token_count,
                    "timestamp": chunk.timestamp,
                    **chunk.metadata
                }
                for chunk in chunks
            ]
            
            # Add to collection
            collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
            )
            
            logger.info(f"Added {len(chunks)} chunks to {document_type} collection")
            return True
            
        except Exception as e:
            logger.error(f"Error adding chunks to vector store: {e}")
            return False
    
    
    def semantic_search(
        self,
        query_embedding: List[float],
        document_type: Optional[str] = None,
        top_k: int = 5
    ) -> List[RetrievalResult]:
        """
        Perform semantic search using embeddings
        
        Args:
            query_embedding: Query vector embedding
            document_type: Filter by document type (None for both)
            top_k: Number of results to return
        
        Returns:
            List of retrieval results
        """
        try:
            # Determine which collections to search
            if document_type == "procurement":
                collections = [self.procurement_collection]
            elif document_type == "constitution":
                collections = [self.constitution_collection]
            else:
                collections = [self.procurement_collection, self.constitution_collection]
            
            all_results = []
            
            for collection in collections:
                # Query the collection
                results = collection.query(
                    query_embeddings=[query_embedding],
                    n_results=top_k
                )
                
                # Format results
                if results['ids'] and results['ids'][0]:
                    for i in range(len(results['ids'][0])):
                        result = RetrievalResult(
                            chunk_id=results['ids'][0][i],
                            text=results['documents'][0][i],
                            document_type=results['metadatas'][0][i].get('document_type', 'unknown'),
                            section=results['metadatas'][0][i].get('section', 'N/A'),
                            article_number=results['metadatas'][0][i].get('article_number', 'N/A'),
                            distance=results['distances'][0][i],
                            relevance_score=1 / (1 + results['distances'][0][i]),
                            metadata=results['metadatas'][0][i]
                        )
                        all_results.append(result)
            
            # Sort by relevance score
            all_results.sort(key=lambda x: x.relevance_score, reverse=True)
            
            logger.info(f"Semantic search returned {len(all_results[:top_k])} results")
            return all_results[:top_k]
            
        except Exception as e:
            logger.error(f"Error in semantic search: {e}")
            return []
    
    
    def get_collection_stats(self, document_type: str) -> Dict[str, Any]:
        """
        Get statistics for a collection
        
        Args:
            document_type: 'procurement' or 'constitution'
        
        Returns:
            Statistics dictionary
        """
        try:
            collection = (
                self.procurement_collection if document_type == "procurement"
                else self.constitution_collection
            )
            
            count = collection.count()
            
            return {
                "document_type": document_type,
                "total_chunks": count,
                "collection_name": collection.name
            }
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {"error": str(e)}
    
    
    def delete_collection(self, document_type: str) -> bool:
        """
        Delete a collection
        
        Args:
            document_type: 'procurement' or 'constitution'
        
        Returns:
            Success status
        """
        try:
            collection_name = (
                "nepal_procurement_law" if document_type == "procurement"
                else "nepal_constitution"
            )
            
            self.client.delete_collection(name=collection_name)
            logger.info(f"Deleted collection: {collection_name}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting collection: {e}")
            return False
    
    
    def reset_database(self) -> bool:
        """
        Reset the entire database (use with caution!)
        
        Returns:
            Success status
        """
        try:
            logger.warning("⚠️  Resetting database...")
            self.client.reset()
            
            # Recreate collections
            self.procurement_collection = self.client.get_or_create_collection(
                name="nepal_procurement_law"
            )
            self.constitution_collection = self.client.get_or_create_collection(
                name="nepal_constitution"
            )
            
            logger.info("✅ Database reset complete")
            return True
            
        except Exception as e:
            logger.error(f"Error resetting database: {e}")
            return False