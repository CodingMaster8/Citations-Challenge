import json
import logging
from typing import List, Dict, Optional
from pathlib import Path
from src.models import Entity, EnrichedEntity
from src.config import SphinxConfig
import os
import asyncio

logger = logging.getLogger(__name__)


def load_entity(file_path: str) -> Entity:
    """Load an entity profile from a JSON file and return an Entity model instance.
    
    Args:
        file_path: Path to the JSON file containing entity data
        
    Returns:
        Entity: Parsed entity model instance
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        json.JSONDecodeError: If the file contains invalid JSON
        ValueError: If the JSON doesn't match Entity schema
    """
    try:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Entity file not found: {file_path}")
        
        with open(path, "r", encoding="utf-8") as f:
            profile = json.load(f)
        
        return Entity(**profile)
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in {file_path}: {e}")
        raise
    except Exception as e:
        logger.error(f"Failed to load entity from {file_path}: {e}")
        raise


def calculate_embedding(text: str, config: SphinxConfig) -> list[float]:
    """Calculate the vector embedding for a given text using OpenAI embeddings.
    
    Args:
        text: Text to embed
        
    Returns:
        list[float]: Vector embedding
        
    Raises:
        ValueError: If text is empty
        Exception: If embedding calculation fails
    """
    if not text or not text.strip():
        raise ValueError("Cannot calculate embedding for empty text")
    
    try:
        embedding_model = config.embedding_model
        embedding = embedding_model.embed_query(text)
        return embedding
    except Exception as e:
        logger.error(f"Failed to calculate embedding for text: {text[:100]}... Error: {e}")
        raise

async def calculate_embeddings_batch(texts: List[str], config: SphinxConfig) -> List[list[float]]:
    """Calculate embeddings for multiple texts in a single API call.
    
    Args:
        texts: List of texts to embed
        config: SphinxConfig with embedding model
        
    Returns:
        List of embeddings in same order as texts
    """
    if not texts:
        return []
    
    try:
        # OpenAI supports batching up to 2048 texts per request
        embedding_model = config.embedding_model
        embeddings = await asyncio.to_thread(embedding_model.embed_documents, texts)
        return embeddings
    except Exception as e:
        logger.error(f"Failed to calculate batch embeddings: {e}")
        raise

def save_enriched_entity(enriched_entity: EnrichedEntity, entity_name: str, folder_path: str) -> None:
    """Save an enriched entity to a JSON file.
    
    Args:
        enriched_entity: EnrichedEntity model instance to save
        entity_name: Name of the entity (used for filename)
        folder_path: Folder path where the JSON file should be saved
        
    Raises:
        OSError: If directory creation or file writing fails
        ValueError: If entity_name is invalid
    """
    if not entity_name or not entity_name.strip():
        raise ValueError("Entity name cannot be empty")
    
    try:
        # Create folder if it doesn't exist
        os.makedirs(folder_path, exist_ok=True)
        
        # Create filename from entity name (sanitize filename)
        safe_name = "".join(c if c.isalnum() or c in (' ', '_', '-') else '_' for c in entity_name)
        filename = f"{safe_name.replace(' ', '_')}.json"
        output_path = os.path.join(folder_path, filename)
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(enriched_entity.model_dump(), f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved enriched entity to: {output_path}")
    except OSError as e:
        logger.error(f"Failed to save enriched entity {entity_name}: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error saving entity {entity_name}: {e}")
        raise
    

def save_fact_source_mappings(
    facts: List[str],
    fact_citations: Dict[str, List[int]],
    citation_to_url: Dict[int, str],
    citation_to_source: Dict[int, str],
    entity_name: str,
    folder_path: str
) -> None:
    """Save fact-to-source mappings to a JSON file for later evaluation.
    
    Args:
        facts: List of facts extracted from the summary
        fact_citations: Mapping of facts to their validated citation numbers
        citation_to_url: Mapping of citation numbers to source URLs
        entity_name: Name of the entity (used for filename)
        folder_path: Folder path where the JSON file should be saved
    """
    from datetime import datetime
    
    os.makedirs(folder_path, exist_ok=True)
    
    # Build sources lookup
    sources = {}
    all_citations = set()
    for citations in fact_citations.values():
        all_citations.update(citations)
    
    for citation_num in all_citations:
        url = citation_to_url[citation_num]
        sources[str(citation_num)] = {
            "url": str(url),
            "citation_number": citation_num,
            "text": citation_to_source[citation_num]
        }
    
    # Build facts array
    facts_data = []
    for idx, fact in enumerate(facts, 1):
        validated_sources = fact_citations.get(fact, [])
        
        facts_data.append({
            "fact_id": f"fact_{idx:03d}",
            "claim": fact,
            "validated_sources": validated_sources,
            "source_urls": [str(citation_to_url[cite]) for cite in validated_sources],
            "verification_status": "verified" if validated_sources else "unverified"
        })
    
    # Create complete structure
    evaluation_data = {
        "entity_id": entity_name.lower().replace(" ", "_"),
        "entity_name": entity_name,
        "evaluation_date": datetime.now().isoformat(),
        "total_facts": len(facts),
        "verified_facts": sum(1 for f in facts_data if f["verification_status"] == "verified"),
        "facts": facts_data,
        "sources": sources
    }
    
    # Save to file
    filename = f"{entity_name.replace(' ', '_')}_facts.json"
    output_path = os.path.join(folder_path, filename)
    
    with open(output_path, "w") as f:
        json.dump(evaluation_data, f, indent=2, ensure_ascii=False)
    
    print(f"Saved fact-source mappings to: {output_path}")