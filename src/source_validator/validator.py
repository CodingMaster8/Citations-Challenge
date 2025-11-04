"""Implementation for the source validator agent."""

from typing import Dict

from langchain.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import Runnable
from langfuse.decorators import langfuse_context, observe

from .validator_models import SourceValidatorOutput
from .prompt import SOURCE_VALIDATOR



@observe
async def source_validator(
    llm: Runnable,
    original_facts: Dict[str, None],
    fact: str,
    sources: Dict[int, str],
) -> SourceValidatorOutput:
    """
    Process text to determine optimal chunking points and update document summary.

    Uses an LLM to analyze text and determine where to split content into semantically
    coherent chunks.

    Parameters
    ----------
    llm : Runnable
        Language model to use for chunking decisions
    fact : str
        Fact to validate against sources
    sources : List[str]
        List of source texts to validate the fact against

    Returns
    -------
    SourceValidatorOutput
        Contains the list of indices of validated sources

    Raises
    ------
    ValueError
        If no language model is provided
    """
    langfuse_handler = langfuse_context.get_current_langchain_handler()

    # Set up a parser + inject instructions into the prompt template.
    parser = PydanticOutputParser(pydantic_object=SourceValidatorOutput)

    formatted_original_facts = ""
    for key, value in original_facts.items():
        formatted_original_facts += f"- {key}\n"

    formatted_sources = ""
    for citation_num, source_text in sorted(sources.items()):
        formatted_sources += f"<source_{citation_num}>\n{source_text}\n</source_{citation_num}>\n\n"

    values = {
        "original_facts": formatted_original_facts.strip(),
        "fact": fact,
        "sources": formatted_sources.strip()
    }

    prompt = PromptTemplate(
        template=SOURCE_VALIDATOR,
        input_variables=["original_facts", "fact", "sources"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )

    chain = prompt | llm | parser

    return await chain.ainvoke(values, config={"callbacks": [langfuse_handler]})

