"""
Document Chunker
Intelligently splits legal documents into chunks
"""

from typing import List, Dict, Any, Optional
import re
import tiktoken

from src.models.document import DocumentChunk
from src.utils.logger import get_logger
from config.settings import settings

logger = get_logger(__name__)


class DocumentChunker:
    """
    Chunks legal documents intelligently
    Respects legal structure (Articles, Sections, etc.)
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):
        """
        Initialize chunker
        
        Args:
            chunk_size: Target chunk size in tokens
            chunk_overlap: Overlap between chunks in tokens
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Initialize tokenizer
        self.tokenizer = tiktoken.encoding_for_model("gpt-4")
        
        # Legal structure patterns
        self.patterns = {
            'article': r'(?:Article|अनुच्छेद)\s*(\d+[A-Za-z]?)',
            'section': r'(?:Section|दफा)\s*(\d+[A-Za-z]?)',
            'chapter': r'(?:Chapter|अध्याय)\s*(\d+[A-Za-z]?)',
            'part': r'(?:Part|भाग)\s*(\d+[A-Za-z]?)',
        }
        
        logger.info(f"Document chunker initialized (size: {chunk_size}, overlap: {chunk_overlap})")
    
    
    def chunk_document(
        self,
        text: str,
        document_type: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[DocumentChunk]:
        """
        Chunk a document intelligently
        
        Args:
            text: Document text
            document_type: 'procurement' or 'constitution'
            metadata: Additional metadata
        
        Returns:
            List of DocumentChunk objects
        """
        logger.info(f"Chunking {document_type} document ({len(text)} chars)")
        
        # Try to detect major sections
        sections = self._detect_sections(text, document_type)
        
        chunks = []
        chunk_id = 0
        
        if sections:
            logger.info(f"Detected {len(sections)} sections")
            # Process each section
            for section_name, section_text in sections.items():
                section_chunks = self._chunk_section(
                    text=section_text,
                    section_name=section_name,
                    document_type=document_type,
                    start_id=chunk_id,
                    metadata=metadata
                )
                chunks.extend(section_chunks)
                chunk_id += len(section_chunks)
        else:
            logger.info("No sections detected, chunking entire document")
            # Chunk entire document
            chunks = self._chunk_section(
                text=text,
                section_name="",
                document_type=document_type,
                start_id=0,
                metadata=metadata
            )
        
        logger.info(f"Created {len(chunks)} chunks")
        return chunks
    
    
    def _detect_sections(
        self,
        text: str,
        document_type: str
    ) -> Optional[Dict[str, str]]:
        """
        Detect major sections in document
        
        Args:
            text: Document text
            document_type: Document type
        
        Returns:
            Dictionary of section_name: section_text or None
        """
        sections = {}
        
        # Try Parts first
        part_pattern = self.patterns['part']
        parts = re.split(f'(?={part_pattern})', text, flags=re.IGNORECASE)
        
        if len(parts) > 1:
            for part in parts:
                if not part.strip():
                    continue
                match = re.search(part_pattern, part, flags=re.IGNORECASE)
                if match:
                    part_num = match.group(1)
                    sections[f"Part {part_num}"] = part.strip()
            return sections
        
        # Try Chapters
        chapter_pattern = self.patterns['chapter']
        chapters = re.split(f'(?={chapter_pattern})', text, flags=re.IGNORECASE)
        
        if len(chapters) > 1:
            for chapter in chapters:
                if not chapter.strip():
                    continue
                match = re.search(chapter_pattern, chapter, flags=re.IGNORECASE)
                if match:
                    chapter_num = match.group(1)
                    sections[f"Chapter {chapter_num}"] = chapter.strip()
            return sections
        
        # Try Articles (for constitution)
        if document_type == "constitution":
            article_pattern = self.patterns['article']
            articles = re.split(f'(?={article_pattern})', text, flags=re.IGNORECASE)
            
            if len(articles) > 3:
                for article in articles:
                    if not article.strip():
                        continue
                    match = re.search(article_pattern, article, flags=re.IGNORECASE)
                    if match:
                        article_num = match.group(1)
                        sections[f"Article {article_num}"] = article.strip()
                return sections
        
        # Try Sections (for procurement)
        if document_type == "procurement":
            section_pattern = self.patterns['section']
            secs = re.split(f'(?={section_pattern})', text, flags=re.IGNORECASE)
            
            if len(secs) > 3:
                for sec in secs:
                    if not sec.strip():
                        continue
                    match = re.search(section_pattern, sec, flags=re.IGNORECASE)
                    if match:
                        sec_num = match.group(1)
                        sections[f"Section {sec_num}"] = sec.strip()
                return sections
        
        return None
    
    
    def _chunk_section(
        self,
        text: str,
        section_name: str,
        document_type: str,
        start_id: int,
        metadata: Optional[Dict[str, Any]]
    ) -> List[DocumentChunk]:
        """
        Chunk a single section
        
        Args:
            text: Section text
            section_name: Section identifier
            document_type: Document type
            start_id: Starting chunk ID
            metadata: Additional metadata
        
        Returns:
            List of chunks
        """
        chunks = []
        
        # Tokenize the text
        tokens = self.tokenizer.encode(text)
        
        if len(tokens) <= self.chunk_size:
            # Section fits in one chunk
            chunk = DocumentChunk(
                chunk_id=f"{document_type}_{start_id}",
                text=text.strip(),
                document_type=document_type,
                section=section_name,
                article_number=section_name,
                chunk_index=start_id,
                token_count=len(tokens),
                metadata=metadata or {}
            )
            chunks.append(chunk)
        else:
            # Use sliding window
            chunks = self._sliding_window_chunk(
                text=text,
                tokens=tokens,
                section=section_name,
                document_type=document_type,
                start_id=start_id,
                metadata=metadata
            )
        
        return chunks
    
    
    def _sliding_window_chunk(
        self,
        text: str,
        tokens: List[int],
        section: str,
        document_type: str,
        start_id: int,
        metadata: Optional[Dict[str, Any]]
    ) -> List[DocumentChunk]:
        """
        Split text using sliding window with overlap
        
        Args:
            text: Text to chunk
            tokens: Pre-computed tokens
            section: Section identifier
            document_type: Document type
            start_id: Starting chunk ID
            metadata: Additional metadata
        
        Returns:
            List of chunks
        """
        chunks = []
        chunk_id = start_id
        
        # Calculate stride (step size)
        stride = self.chunk_size - self.chunk_overlap
        
        # Calculate number of chunks
        num_chunks = (len(tokens) - self.chunk_overlap) // stride + 1
        
        for i in range(num_chunks):
            start_idx = i * stride
            end_idx = min(start_idx + self.chunk_size, len(tokens))
            
            # Extract token slice
            chunk_tokens = tokens[start_idx:end_idx]
            
            # Decode back to text
            chunk_text = self.tokenizer.decode(chunk_tokens)
            
            # Create chunk
            chunk = DocumentChunk(
                chunk_id=f"{document_type}_{chunk_id}",
                text=chunk_text.strip(),
                document_type=document_type,
                section=section,
                article_number=section,
                chunk_index=chunk_id,
                token_count=len(chunk_tokens),
                metadata={
                    **(metadata or {}),
                    "total_chunks": num_chunks,
                    "chunk_position": i + 1
                }
            )
            chunks.append(chunk)
            chunk_id += 1
            
            # Break if we've covered all tokens
            if end_idx >= len(tokens):
                break
        
        return chunks
    
    
    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text
        
        Args:
            text: Text to count
        
        Returns:
            Token count
        """
        return len(self.tokenizer.encode(text))