import json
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
    import os
    
    # Create folder if it doesn't exist
    os.makedirs(folder_path, exist_ok=True)
    
    # Create filename from entity name
    filename = f"{entity_name.replace(' ', '_')}.json"
    output_path = os.path.join(folder_path, filename)
    
    with open(output_path, "w") as f:
        json.dump(enriched_entity.model_dump(), f, indent=2, ensure_ascii=False)