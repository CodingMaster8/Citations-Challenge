import re
from .chunking_models import ChunkOutput


def simple_chunk(text: str) -> ChunkOutput:
    """
    Split text into chunks by commas and dots.
    
    Args:
        text (str): The input text to be chunked
        
    Returns:
        List[str]: A list of text chunks, with whitespace stripped
    """
    if not text or not isinstance(text, str):
        return []
    
    # Split by commas and dots using regex
    chunks = re.split(r'[,.]', text)
    
    # Strip whitespace and filter out empty chunks
    chunks = [chunk.strip() for chunk in chunks if chunk.strip()]
    
    return ChunkOutput(chunks=chunks)