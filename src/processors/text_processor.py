"""
Text Processor
Handles plain text files
"""

from typing import Optional
from pathlib import Path

from src.utils.logger import get_logger

logger = get_logger(__name__)


class TextProcessor:
    """
    Process plain text files
    """
    
    def __init__(self):
        """Initialize text processor"""
        logger.info("Text processor initialized")
    
    
    def extract_text(self, text_path: str) -> Optional[str]:
        """
        Read text from file
        
        Args:
            text_path: Path to text file
        
        Returns:
            File content or None if error
        """
        logger.info(f"Reading text file: {text_path}")
        
        try:
            text_file = Path(text_path)
            
            if not text_file.exists():
                logger.error(f"Text file not found: {text_path}")
                return None
            
            # Try different encodings
            encodings = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']
            
            for encoding in encodings:
                try:
                    with open(text_file, 'r', encoding=encoding) as f:
                        text = f.read()
                    
                    logger.info(f"✅ Read {len(text)} characters (encoding: {encoding})")
                    return text
                    
                except UnicodeDecodeError:
                    continue
            
            logger.error("Could not decode file with any encoding")
            return None
            
        except Exception as e:
            logger.error(f"Error reading text file: {e}")
            return None