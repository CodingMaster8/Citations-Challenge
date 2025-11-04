from sklearn.metrics.pairwise import cosine_similarity
from typing import Dict, List, Tuple, Literal
from langchain_openai import ChatOpenAI
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import logging

from .models import EnrichedEntity
from .utils import load_entity, calculate_embedding, save_enriched_entity, save_fact_source_mappings
from .chunking import agentic_chunker, simple_chunk, advance_chunk
from .source_validator import source_validator

logger = logging.getLogger(__name__)

def create_citation_mappings(sources) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Create bidirectional mapping between URLs and citation numbers."""
    url_to_citation = {}
    citation_to_url = {}
    citation_counter = 1
    
    for source in sources:
        if source.url not in url_to_citation:
            url_to_citation[source.url] = citation_counter
            citation_to_url[citation_counter] = source.url
            citation_counter += 1
    
    return url_to_citation, citation_to_url


def calculate_fact_embeddings(facts: List[str]) -> Dict[str, list]:
    """Calculate embeddings for all facts."""
    facts_embeddings = {}
    for fact in facts:
        fact_embedding = calculate_embedding(fact)
        facts_embeddings[fact] = fact_embedding
    return facts_embeddings


def calculate_source_embeddings(sources) -> Dict[str, list]:
    """Calculate embeddings for all sources in parallel."""    
    texts = [source.text for source in sources]
    urls = [source.url for source in sources]
    
    with ThreadPoolExecutor() as executor:
        embeddings = list(executor.map(calculate_embedding, texts))
        sources_embeddings = dict(zip(urls, embeddings))
    return sources_embeddings


def find_relevant_citations(facts_embeddings: Dict[str, list], 
                           sources_embeddings: Dict[str, list],
                           url_to_citation: Dict[str, int],
                           k: int = 3) -> Dict[str, List[int]]:
    """Find top k relevant citations for each fact based on cosine similarity."""
    fact_citations = {}
    
    for fact, fact_embedding in facts_embeddings.items():
        similarities = []
        for source_url, source_embedding in sources_embeddings.items():
            similarity = cosine_similarity(
                [fact_embedding], [source_embedding]
            )[0][0]
            similarities.append((source_url, similarity))
        
        # Sort by similarity and get top k sources
        similarities.sort(key=lambda x: x[1], reverse=True)
        top_k_sources = similarities[:k]

        fact_citations[fact] = [
            url_to_citation[source_url] for source_url, _ in top_k_sources
        ]
    
    return fact_citations


def add_citations_to_summary(facts: List[str], fact_citations: Dict[str, List[int]]) -> str:
    """
    Reconstruct the enriched summary with citation markers.
    
    Args:
        facts: List of facts in order
        fact_citations: Mapping of facts to their citation numbers
    
    Returns:
        Enriched summary with citation markers [1], [2], etc.
    """
    enriched_parts = []
    
    for fact in facts:
        citations = fact_citations.get(fact, [])
        
        # Add the fact
        fact_text = fact.strip()
        
        # Add citation markers if any
        if citations:
            # Sort citations for consistent ordering
            citations_sorted = sorted(set(citations))
            citation_markers = "".join([f"[{c}]" for c in citations_sorted])
            
            # Add citations before the period if fact ends with one
            if fact_text.endswith('.'):
                fact_text = fact_text[:-1] + citation_markers + '.'
            else:
                fact_text = fact_text + citation_markers
        
        enriched_parts.append(fact_text)
    
    # Join facts with spaces
    return ' '.join(enriched_parts)


def generate_footnotes(citation_to_url: Dict[int, str]) -> List[str]:
    """
    Generate formatted footnotes list.
    
    Args:
        citation_to_url: Mapping of citation numbers to URLs
    
    Returns:
        List of formatted footnotes
    """
    footnotes = []
    for citation_num in sorted(citation_to_url.keys()):
        url = citation_to_url[citation_num]
        footnotes.append(f"[{citation_num}] {url}")
    
    return footnotes


async def enrich_entity(profile_path: str, chunking: Literal["simple", "agentic", "advance"] = "advance", top_k: int = 3) -> EnrichedEntity:
    """
    Enrich the output text by adding relevant information from external sources.
    
    Args:
        profile_path (str): Path to the entity profile to be enriched.
    """
    # 1. Load the entity profile from the given path
    entity = load_entity(profile_path)

    # 2. Enrich the summary using researched articles 
    # 2.1 Split the summary into individual facts
    llm = ChatOpenAI(model="gpt-5-chat-latest", temperature=0, max_tokens=4096)

    
    if chunking == "simple":
        chunks_output = simple_chunk(entity.summary)
        facts = chunks_output.chunks
    elif chunking == "advance":
        chunks_output = advance_chunk(entity.summary)
        facts = chunks_output.chunks
    else:
        chunks_output = await agentic_chunker(llm=llm, input_text=entity.summary)
        facts = chunks_output.chunks

    # 2.2 Create citation mappings
    url_to_citation, citation_to_url = create_citation_mappings(entity.researched)

    # 2.3 Calculate embeddings
    facts_embeddings = calculate_fact_embeddings(facts)
    sources_embeddings = calculate_source_embeddings(entity.researched)

    # 2.4 Find relevant citations for each fact
    fact_citations = find_relevant_citations(
        facts_embeddings, sources_embeddings, url_to_citation, k=top_k
    )

    # 2.5 Feed that to a LLM to decide what sources are relevant to the fact
    citation_to_source = {
        url_to_citation[source.url]: source.text 
        for source in entity.researched
    }

    # Create original_facts dictionary from entity.original
    original_facts = {
        f"Name: {entity.original.name}": None,
        f"Date of Birth: {entity.original.dob}": None,
        f"Age: {entity.original.age}": None,
        f"Country: {entity.original.country}": None,
    }
    
    # Optional fields
    if entity.original.city:
        original_facts[f"City: {entity.original.city}"] = None
    if entity.original.address:
        original_facts[f"Address: {entity.original.address}"] = None
    if entity.original.phone:
        original_facts[f"Phone: {entity.original.phone}"] = None
    if entity.original.email:
        original_facts[f"Email: {entity.original.email}"] = None

    validated_fact_citations = {}

    for fact in facts:
        # Get only the potential citations for this fact
        candidate_citations = fact_citations[fact]
        
        # Filter sources to only include candidates
        candidate_sources = {
            citation: citation_to_source[citation]
            for citation in candidate_citations
        }
        
        validated_sources = await source_validator(
            llm=llm,
            original_facts=original_facts,
            fact=fact,
            sources=candidate_sources  # Pass only top k candidates
        )
        
        validated_fact_citations[fact] = validated_sources.sources

        # Debug logs (can be removed later)
        logger.info(f"Fact: {fact}")
        logger.info(f"Validated Sources: {validated_sources.sources}")
        logger.info(f"Source URLs: {[citation_to_url[citation] for citation in validated_sources.sources]}")

    # 3. Reconstruct enriched summary with citations
    enriched_summary = add_citations_to_summary(facts, validated_fact_citations)
    
    # 4. Generate footnotes list (only for citations that were actually used)
    used_citations = set()
    for citations in validated_fact_citations.values():
        used_citations.update(citations)
    
    # Filter to only used citations
    used_citation_to_url = {
        num: url for num, url in citation_to_url.items() 
        if num in used_citations
    }
    footnotes = generate_footnotes(used_citation_to_url)
    
    enriched_entity = EnrichedEntity(
        enriched_summary=enriched_summary,
        footnotes=footnotes
    )

    project_root = Path(__file__).parent.parent
    output_folder = project_root / "data" / "enriched_profiles"
    evaluations_folder = project_root / "data" / "evaluations"

    save_fact_source_mappings(
        facts=facts,
        fact_citations=validated_fact_citations,
        citation_to_url=citation_to_url,
        citation_to_source=citation_to_source,
        entity_name=entity.original.name,
        folder_path=str(evaluations_folder)
    )
    
    # Save to a JSON file
    save_enriched_entity(
        enriched_entity=enriched_entity,
        entity_name=entity.original.name,
        folder_path=str(output_folder)
    )

    # 5. Return enriched entity
    return enriched_entity
