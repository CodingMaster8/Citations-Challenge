LLM_JUDGE_PROMPT = """You are an expert fact-checker evaluating whether citations accurately support the fact.

ORIGINAL ENTITY FACTS:
{original_facts}

FACT TO VERIFY:
{fact}

FACT ID:
{fact_id}

CITED SOURCES:
{cited_sources}

Your task is to determine if the cited sources ACCURATELY and SUFFICIENTLY support the fact.

Evaluation criteria:
1. Does each cited source actually contain information that supports the claim?
2. Are all parts of the fact supported by the citations?
3. Are there any citations that don't actually support the fact?
4. Is there enough evidence from the sources to verify the claim?

Consider:
- Direct statements vs. inferences
- Specificity of claims (dates, numbers, names) vs. what sources provide
- Whether sources contradict or support each element of the fact
- If facts reference original entity data, verify consistency

{format_instructions}
"""