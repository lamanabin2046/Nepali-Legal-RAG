"""
PDF Processor
Extracts text from PDF files
"""

from typing import Optional
from pathlib import Path
import PyPDF2

from src.utils.logger import get_logger

logger = get_logger(__name__)


class PDFProcessor:
    """
    Process PDF documents
    """
    
    def __init__(self):
        """Initialize PDF processor"""
        logger.info("PDF processor initialized")
    
    
    def extract_text(self, pdf_path: str) -> Optional[str]:
        """
        Extract text from PDF file
        
        Args:
            pdf_path: Path to PDF file
        
        Returns:
            Extracted text or None if error
        """
        logger.info(f"Extracting text from PDF: {pdf_path}")
        
        try:
            pdf_file = Path(pdf_path)
            
            if not pdf_file.exists():
                logger.error(f"PDF file not found: {pdf_path}")
                return None
            
            text_parts = []
            
            with open(pdf_file, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                num_pages = len(pdf_reader.pages)
                logger.info(f"Processing {num_pages} pages")
                
                for page_num in range(num_pages):
                    page = pdf_reader.pages[page_num]
                    text = page.extract_text()
                    
                    if text.strip():
                        text_parts.append(text)
                    
                    if (page_num + 1) % 10 == 0:
                        logger.info(f"Processed {page_num + 1}/{num_pages} pages")
            
            full_text = "\n\n".join(text_parts)
            
            logger.info(f"✅ Extracted {len(full_text)} characters from {num_pages} pages")
            
            return full_text
            
        except Exception as e:
            logger.error(f"Error extracting text from PDF: {e}")
            return None
    
    
    def is_valid_pdf(self, pdf_path: str) -> bool:
        """
        Check if file is a valid PDF
        
        Args:
            pdf_path: Path to PDF file
        
        Returns:
            True if valid PDF
        """
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                # Try to access first page
                _ = len(pdf_reader.pages)
            return True
        except Exception as e:
            logger.error(f"Invalid PDF: {e}")
            return False