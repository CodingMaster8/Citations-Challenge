import re
from .chunking_models import ChunkOutput


def advance_chunk(text: str) -> ChunkOutput:
    """
    Split text into chunks by commas and dots, while preserving special patterns.
    
    Handles edge cases:
    - Email addresses (user@example.com)
    - URLs (http://example.com, www.example.com)
    - Acronyms (U.S.A., Ph.D., etc.)
    - Decimal numbers (3.14, 1,000.50)
    - Abbreviations (Dr., Mr., Ms., Inc., Ltd., etc.)
    - Ellipsis (...)
    - File extensions (.txt, .json, etc.)
    
    Args:
        text (str): The input text to be chunked
        
    Returns:
        ChunkOutput: A ChunkOutput object containing a list of text chunks
    """
    if not text or not isinstance(text, str):
        return ChunkOutput(chunks=[])
    
    # Define patterns to preserve (temporarily replace with placeholders)
    patterns_to_preserve = [
        # Email addresses
        (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', 'EMAIL'),
        # URLs (http/https)
        (r'https?://[^\s,]+', 'URL'),
        # URLs (www)
        (r'www\.[^\s,]+', 'WWWURL'),
        # Decimal numbers with commas (e.g., 1,000.50 or 1.000,50)
        (r'\b\d{1,3}(?:[.,]\d{3})*[.,]\d+\b', 'DECIMAL'),
        # Simple decimals (e.g., 3.14)
        (r'\b\d+\.\d+\b', 'NUMBER'),
        # Acronyms with dots (e.g., U.S.A., Ph.D.)
        (r'\b(?:[A-Z]\.){2,}', 'ACRONYM'),
        # Common abbreviations
        (r'\b(?:Dr|Mr|Mrs|Ms|Prof|Sr|Jr|Inc|Ltd|Co|Corp|etc|vs|i\.e|e\.g)\.', 'ABBREV'),
        # Ellipsis
        (r'\.{3,}', 'ELLIPSIS'),
        # File extensions (only if preceded by filename-like pattern)
        (r'\b\w+\.\w{2,4}\b', 'FILEEXT'),
    ]
    
    # Store preserved patterns with their placeholders
    preserved = []
    working_text = text
    
    # Replace patterns with unique placeholders
    for pattern, placeholder_type in patterns_to_preserve:
        matches = list(re.finditer(pattern, working_text))
        for i, match in enumerate(reversed(matches)):  # Reverse to maintain indices
            placeholder = f'__{placeholder_type}{len(preserved)}__'
            preserved.append(match.group())
            working_text = working_text[:match.start()] + placeholder + working_text[match.end():]
    
    # Split by commas and dots
    chunks = re.split(r'(?<=[.,])', working_text)
    
    # Restore preserved patterns in each chunk
    restored_chunks = []
    for chunk in chunks:
        # Find and replace placeholders in reverse order
        for i in range(len(preserved) - 1, -1, -1):
            for placeholder_type in ['EMAIL', 'URL', 'WWWURL', 'DECIMAL', 'NUMBER', 'ACRONYM', 'ABBREV', 'ELLIPSIS', 'FILEEXT']:
                placeholder = f'__{placeholder_type}{i}__'
                if placeholder in chunk:
                    chunk = chunk.replace(placeholder, preserved[i])
        
        restored_chunks.append(chunk)
    
    # Strip whitespace and filter out empty chunks
    chunks = [chunk.strip() for chunk in restored_chunks if chunk.strip()]
    
    return ChunkOutput(chunks=chunks)