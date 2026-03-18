"""
DOCX Processor
Extracts text from Word documents
"""

from typing import Optional
from pathlib import Path
from docx import Document

from src.utils.logger import get_logger

logger = get_logger(__name__)


class DOCXProcessor:
    """
    Process DOCX documents
    """
    
    def __init__(self):
        """Initialize DOCX processor"""
        logger.info("DOCX processor initialized")
    
    
    def extract_text(self, docx_path: str) -> Optional[str]:
        """
        Extract text from DOCX file
        
        Args:
            docx_path: Path to DOCX file
        
        Returns:
            Extracted text or None if error
        """
        logger.info(f"Extracting text from DOCX: {docx_path}")
        
        try:
            docx_file = Path(docx_path)
            
            if not docx_file.exists():
                logger.error(f"DOCX file not found: {docx_path}")
                return None
            
            doc = Document(docx_file)
            
            text_parts = []
            
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text_parts.append(paragraph.text)
            
            full_text = "\n\n".join(text_parts)
            
            logger.info(f"✅ Extracted {len(full_text)} characters from {len(doc.paragraphs)} paragraphs")
            
            return full_text
            
        except Exception as e:
            logger.error(f"Error extracting text from DOCX: {e}")
            return None
    
    
    def is_valid_docx(self, docx_path: str) -> bool:
        """
        Check if file is a valid DOCX
        
        Args:
            docx_path: Path to DOCX file
        
        Returns:
            True if valid DOCX
        """
        try:
            doc = Document(docx_path)
            # Try to access paragraphs
            _ = len(doc.paragraphs)
            return True
        except Exception as e:
            logger.error(f"Invalid DOCX: {e}")
            return False