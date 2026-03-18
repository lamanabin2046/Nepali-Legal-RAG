"""
Document Ingestion Script
Bulk upload documents to the RAG system
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.rag_engine import NepalLegalRAG
from src.processors.pdf_processor import PDFProcessor
from src.processors.docx_processor import DOCXProcessor
from src.processors.text_processor import TextProcessor
from src.utils.logger import get_logger
from config.settings import settings

logger = get_logger(__name__)


class DocumentIngester:
    """
    Handles bulk document ingestion
    """
    
    def __init__(self, rag_system: NepalLegalRAG):
        """
        Initialize ingester
        
        Args:
            rag_system: Initialized RAG system
        """
        self.rag = rag_system
        
        # Initialize processors
        self.pdf_processor = PDFProcessor()
        self.docx_processor = DOCXProcessor()
        self.text_processor = TextProcessor()
        
        logger.info("Document ingester initialized")
    
    
    def ingest_file(
        self,
        file_path: str,
        document_type: str,
        title: str = None
    ) -> bool:
        """
        Ingest a single file
        
        Args:
            file_path: Path to file
            document_type: 'procurement' or 'constitution'
            title: Document title (optional)
        
        Returns:
            Success status
        """
        file = Path(file_path)
        
        if not file.exists():
            logger.error(f"File not found: {file_path}")
            return False
        
        logger.info(f"Ingesting: {file.name}")
        
        # Extract text based on file type
        ext = file.suffix.lower()
        text = None
        
        if ext == '.pdf':
            text = self.pdf_processor.extract_text(str(file))
        elif ext == '.docx':
            text = self.docx_processor.extract_text(str(file))
        elif ext in ['.txt', '.md']:
            text = self.text_processor.extract_text(str(file))
        else:
            logger.error(f"Unsupported file type: {ext}")
            return False
        
        if not text:
            logger.error(f"Failed to extract text from: {file.name}")
            return False
        
        # Use filename as title if not provided
        if not title:
            title = file.stem
        
        # Add to RAG system
        success = self.rag.add_document(
            text=text,
            document_type=document_type,
            title=title
        )
        
        if success:
            logger.info(f"✅ Successfully ingested: {file.name}")
        else:
            logger.error(f"❌ Failed to ingest: {file.name}")
        
        return success
    
    
    def ingest_directory(
        self,
        directory_path: str,
        document_type: str,
        file_extensions: list = None
    ) -> dict:
        """
        Ingest all files in a directory
        
        Args:
            directory_path: Path to directory
            document_type: 'procurement' or 'constitution'
            file_extensions: List of extensions to process
        
        Returns:
            Statistics dictionary
        """
        directory = Path(directory_path)
        
        if not directory.exists():
            logger.error(f"Directory not found: {directory_path}")
            return {"error": "Directory not found"}
        
        if file_extensions is None:
            file_extensions = ['.pdf', '.docx', '.txt', '.md']
        
        logger.info(f"Ingesting directory: {directory_path}")
        
        stats = {
            'total_files': 0,
            'processed': 0,
            'failed': 0,
            'skipped': 0
        }
        
        # Process all files
        for file in directory.iterdir():
            if file.is_file():
                stats['total_files'] += 1
                
                ext = file.suffix.lower()
                
                if ext not in file_extensions:
                    logger.info(f"Skipping: {file.name} (unsupported extension)")
                    stats['skipped'] += 1
                    continue
                
                success = self.ingest_file(
                    file_path=str(file),
                    document_type=document_type
                )
                
                if success:
                    stats['processed'] += 1
                else:
                    stats['failed'] += 1
        
        # Print summary
        logger.info("="*60)
        logger.info("INGESTION SUMMARY")
        logger.info("="*60)
        logger.info(f"Total files: {stats['total_files']}")
        logger.info(f"Processed: {stats['processed']}")
        logger.info(f"Failed: {stats['failed']}")
        logger.info(f"Skipped: {stats['skipped']}")
        logger.info("="*60)
        
        return stats


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Ingest legal documents into the RAG system"
    )
    
    parser.add_argument(
        'path',
        help="Path to file or directory"
    )
    
    parser.add_argument(
        '--type',
        choices=['procurement', 'constitution'],
        required=True,
        help="Document type"
    )
    
    parser.add_argument(
        '--title',
        help="Document title (for single file only)"
    )
    
    parser.add_argument(
        '--extensions',
        nargs='+',
        default=['.pdf', '.docx', '.txt'],
        help="File extensions to process (for directory)"
    )
    
    args = parser.parse_args()
    
    # Initialize RAG system
    logger.info("Initializing RAG system...")
    
    try:
        rag = NepalLegalRAG()
    except Exception as e:
        logger.error(f"Failed to initialize RAG system: {e}")
        logger.error("Make sure OPENAI_API_KEY is set in .env file")
        sys.exit(1)
    
    # Initialize ingester
    ingester = DocumentIngester(rag)
    
    # Process path
    path = Path(args.path)
    
    if path.is_file():
        # Single file
        success = ingester.ingest_file(
            file_path=str(path),
            document_type=args.type,
            title=args.title
        )
        
        sys.exit(0 if success else 1)
    
    elif path.is_dir():
        # Directory
        stats = ingester.ingest_directory(
            directory_path=str(path),
            document_type=args.type,
            file_extensions=args.extensions
        )
        
        # Exit with error if any files failed
        sys.exit(0 if stats['failed'] == 0 else 1)
    
    else:
        logger.error(f"Path not found: {args.path}")
        sys.exit(1)


if __name__ == "__main__":
    main()