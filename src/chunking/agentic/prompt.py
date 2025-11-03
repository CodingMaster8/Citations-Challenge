"""Prompts for the agentic chunker."""

AGENTIC_CHUNKING="""
You are an assistant tasked with splitting a document into chunks based on logical breaks in the text.
This logical breaks must be facts.

Do not explain your reasons, just output the JSON response.

<guidelines>
 Here's a comprehensive list of rules:

    1. ** Identify the best line or separator where the text can be split, ensuring semantic coherence.
    2. ** Take into consideration the separators like commas or dots.
    3. ** Avoid splitting in the middle of a sentence or thought.

</guidelines>

### Input:
Document Lines to Analyze:
{input_text}

<format_instructions>
{format_instructions}
</format_instructions>

The output must be a valid JSON. Nothing else.
"""
