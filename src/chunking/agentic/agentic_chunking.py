"""Implementation for agentic chunking."""

from typing import List

from langchain.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import Runnable
from langfuse.decorators import langfuse_context, observe

from ..chunking_models import ChunkOutput
from .prompt import AGENTIC_CHUNKING


@observe
async def agentic_chunker(
    llm: Runnable,
    input_text: str,
) -> ChunkOutput:
    """
    Process text to determine optimal chunking points and update document summary.

    Uses an LLM to analyze text and determine where to split content into semantically
    coherent chunks.

    Parameters
    ----------
    llm : Runnable
        Language model to use for chunking decisions
    input_text : str
        Text to analyze for chunking

    Returns
    -------
    ChunkOutput
        Contains the list of determined chunks

    Raises
    ------
    ValueError
        If no language model is provided
    """
    langfuse_handler = langfuse_context.get_current_langchain_handler()

    # Set up a parser + inject instructions into the prompt template.
    parser = PydanticOutputParser(pydantic_object=ChunkOutput)

    values = {
        "input_text": input_text,
    }

    prompt = PromptTemplate(
        template=AGENTIC_CHUNKING,
        input_variables=["input_text"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )

    chain = prompt | llm | parser

    return await chain.ainvoke(values, config={"callbacks": [langfuse_handler]})

