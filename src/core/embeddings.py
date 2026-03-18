"""
Embedding Generation
Handles OpenAI embedding creation with caching
"""

from typing import List, Dict
from openai import OpenAI
import hashlib
import json
from pathlib import Path

from src.utils.logger import get_logger
from config.settings import settings

logger = get_logger(__name__)


class EmbeddingGenerator:
    """
    Generate embeddings using OpenAI with caching
    """
    
    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        cache_dir: str = "./data/embedding_cache"
    ):
        """
        Initialize embedding generator
        
        Args:
            api_key: OpenAI API key
            model: Embedding model name
            cache_dir: Directory to cache embeddings
        """
        self.client = OpenAI(api_key=api_key)
        self.model = model
        
        # Setup cache
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / f"{model}_cache.json"
        
        # Load existing cache
        self.cache = self._load_cache()
        
        logger.info(f"Embedding generator initialized with model: {model}")
        logger.info(f"Cache size: {len(self.cache)} embeddings")
    
    
    def _load_cache(self) -> Dict[str, List[float]]:
        """Load embedding cache from disk"""
        try:
            if self.cache_file.exists():
                with open(self.cache_file, 'r') as f:
                    cache = json.load(f)
                logger.info(f"Loaded {len(cache)} cached embeddings")
                return cache
        except Exception as e:
            logger.warning(f"Could not load cache: {e}")
        
        return {}
    
    
    def _save_cache(self):
        """Save embedding cache to disk"""
        try:
            with open(self.cache_file, 'w') as f:
                json.dump(self.cache, f)
            logger.debug(f"Saved {len(self.cache)} embeddings to cache")
        except Exception as e:
            logger.error(f"Error saving cache: {e}")
    
    
    def _get_cache_key(self, text: str) -> str:
        """Generate cache key from text"""
        return hashlib.md5(text.encode()).hexdigest()
    
    
    def generate_embedding(
        self,
        text: str,
        use_cache: bool = True
    ) -> List[float]:
        """
        Generate embedding for a single text
        
        Args:
            text: Text to embed
            use_cache: Whether to use cache
        
        Returns:
            Embedding vector
        """
        # Check cache first
        if use_cache:
            cache_key = self._get_cache_key(text)
            if cache_key in self.cache:
                logger.debug("Using cached embedding")
                return self.cache[cache_key]
        
        try:
            # Call OpenAI API
            response = self.client.embeddings.create(
                model=self.model,
                input=text
            )
            
            embedding = response.data[0].embedding
            
            # Cache the result
            if use_cache:
                cache_key = self._get_cache_key(text)
                self.cache[cache_key] = embedding
                
                # Save cache periodically (every 10 new embeddings)
                if len(self.cache) % 10 == 0:
                    self._save_cache()
            
            logger.debug(f"Generated embedding (dim: {len(embedding)})")
            return embedding
            
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            # Return zero vector as fallback
            return [0.0] * 1536  # Default dimension for text-embedding-3-small
    
    
    def generate_embeddings_batch(
        self,
        texts: List[str],
        use_cache: bool = True,
        batch_size: int = 100
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple texts in batches
        
        Args:
            texts: List of texts to embed
            use_cache: Whether to use cache
            batch_size: Number of texts per API call
        
        Returns:
            List of embedding vectors
        """
        embeddings = []
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            # Check cache for each text
            batch_embeddings = []
            uncached_texts = []
            uncached_indices = []
            
            for j, text in enumerate(batch):
                if use_cache:
                    cache_key = self._get_cache_key(text)
                    if cache_key in self.cache:
                        batch_embeddings.append(self.cache[cache_key])
                        continue
                
                uncached_texts.append(text)
                uncached_indices.append(j)
            
            # Generate embeddings for uncached texts
            if uncached_texts:
                try:
                    response = self.client.embeddings.create(
                        model=self.model,
                        input=uncached_texts
                    )
                    
                    new_embeddings = [item.embedding for item in response.data]
                    
                    # Cache new embeddings
                    if use_cache:
                        for text, embedding in zip(uncached_texts, new_embeddings):
                            cache_key = self._get_cache_key(text)
                            self.cache[cache_key] = embedding
                    
                    # Insert into batch at correct positions
                    for idx, embedding in zip(uncached_indices, new_embeddings):
                        batch_embeddings.insert(idx, embedding)
                    
                    logger.info(f"Generated {len(new_embeddings)} new embeddings")
                    
                except Exception as e:
                    logger.error(f"Error in batch embedding: {e}")
                    # Fill with zero vectors
                    for idx in uncached_indices:
                        batch_embeddings.insert(idx, [0.0] * 1536)
            
            embeddings.extend(batch_embeddings)
        
        # Save cache after batch processing
        if use_cache:
            self._save_cache()
        
        logger.info(f"Generated total {len(embeddings)} embeddings")
        return embeddings
    
    
    def get_cache_stats(self) -> Dict[str, int]:
        """Get cache statistics"""
        return {
            "cached_embeddings": len(self.cache),
            "cache_file": str(self.cache_file),
            "model": self.model
        }