import json
from typing import List, Dict
from src.models import Entity, EnrichedEntity
from langchain_openai import OpenAIEmbeddings
import os


def load_entity(file_path: str) -> Entity:
    """Load an entity profile from a JSON file and return an Entity model instance."""
    with open(file_path, "r") as f:
        profile = json.load(f)
    return Entity(**profile)


def calculate_embedding(text: str) -> list[float]:
    """Calculate the vector embedding for a given text using OpenAI embeddings."""
    embedding_model = OpenAIEmbeddings()
    embedding = embedding_model.embed_query(text)
    return embedding


def save_enriched_entity(enriched_entity: EnrichedEntity, entity_name: str, folder_path: str) -> None:
    """Save an enriched entity to a JSON file.
    
    Args:
        enriched_entity: EnrichedEntity model instance to save
        entity_name: Name of the entity (used for filename)
        folder_path: Folder path where the JSON file should be saved
    """
    
    # Create folder if it doesn't exist
    os.makedirs(folder_path, exist_ok=True)
    
    # Create filename from entity name
    filename = f"{entity_name.replace(' ', '_')}.json"
    output_path = os.path.join(folder_path, filename)
    
    with open(output_path, "w") as f:
        json.dump(enriched_entity.model_dump(), f, indent=2, ensure_ascii=False)
    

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