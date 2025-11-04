"""Configuration management for the referenced project."""
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field, ConfigDict
from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
import logging

logger = logging.getLogger(__name__)


class SphinxConfig(BaseModel):
    """Configuration for the Sphinx enrichment pipeline.
    
    This class manages the LLM and embedding model instances used throughout
    the enrichment process. It ensures models are properly initialized and
    provides a clean interface for the enrichment pipeline.
    
    Parameters
    ----------
    embedding_model : Embeddings
        The embedding model to use for semantic similarity calculations.
    embedding_dimension : int
        The dimension of the embedding vectors.
    llm : BaseChatModel
        The LLM to use for fact extraction and source validation.
    semantic_similarity_function : str
        The similarity function to use (default: "cosine").
    top_k_sources : int
        Number of top sources to retrieve per fact.
    min_similarity_threshold : float
        Minimum similarity score to consider a source relevant.
    chunking_method : str
        Method to use for chunking ("simple", "advance", "agentic").
    """
    
    embedding_model: Embeddings = Field(
        description="The embedding model to use for semantic similarity"
    )
    embedding_dimension: int = Field(
        description="The dimension of the embedding vectors"
    )
    llm: BaseChatModel = Field(
        description="The LLM to use for fact extraction and validation"
    )
    semantic_similarity_function: str = Field(
        default="cosine",
        description="The similarity function to use for embeddings"
    )
    top_k_sources: int = Field(
        default=3,
        ge=1,
        description="Number of top sources to retrieve per fact"
    )
    min_similarity_threshold: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score for source relevance"
    )
    chunking_method: str = Field(
        default="advance",
        description="Chunking method: 'simple', 'advance', or 'agentic'"
    )
    
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    def __init__(self, _trusted_instantiation=None, **data):
        """Initialize a SphinxConfig instance.
        
        Parameters
        ----------
        _trusted_instantiation : bool
            Whether the instantiation is trusted
        **data : dict
            Configuration parameters
            
        Raises
        ------
        RuntimeError
            If direct instantiation is attempted without using create()
        """
        if not _trusted_instantiation:
            raise RuntimeError(
                "Direct instantiation of SphinxConfig is not allowed. "
                "Use SphinxConfig.create()"
            )
        super().__init__(**data)
    
    @classmethod
    def create(
        cls,
        embedding_model: Embeddings,
        llm: BaseChatModel,
        embedding_dimension: int = 1536,
        semantic_similarity_function: str = "cosine",
        top_k_sources: int = 3,
        min_similarity_threshold: float = 0.3,
        chunking_method: str = "advance",
        **kwargs
    ) -> "SphinxConfig":
        """Create a SphinxConfig instance with custom models.
        
        Parameters
        ----------
        embedding_model : Embeddings
            The embedding model to use
        llm : BaseChatModel
            The LLM to use
        **kwargs : dict
            Additional configuration parameters
            
        Returns
        -------
        SphinxConfig
            The fully initialized configuration
        """
        
        config_data = {
            "embedding_model": embedding_model,
            "llm": llm,
            "embedding_dimension": embedding_dimension,
            "semantic_similarity_function": semantic_similarity_function,
            "top_k_sources": top_k_sources,
            "min_similarity_threshold": min_similarity_threshold,
            "chunking_method": chunking_method,
            **kwargs
        }
        
        instance = cls(_trusted_instantiation=True, **config_data)

        return instance
    
