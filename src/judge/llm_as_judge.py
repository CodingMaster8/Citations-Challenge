"""Write an eval script that uses LLM-as-judge to review how accurate the footnotes are and track your progress."""
import json
import asyncio
from pathlib import Path
from typing import Dict, List
from datetime import datetime as dt
from langchain.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import Runnable
from langfuse.decorators import langfuse_context, observe

from .judge_models import FactVerificationResult, EvaluationReport
from .prompt import LLM_JUDGE_PROMPT



@observe
async def llm_judge(
    llm: Runnable,
    original_facts: Dict[str, None],
    fact: str,
    fact_id: str,
    cited_source_numbers: List[int],
    citation_to_source: Dict[int, str],
) -> FactVerificationResult:
    """
    Evaluate if citations accurately support a fact.
    
    Parameters
    ----------
    llm : ChatOpenAI
        Language model to use for evaluation
    fact : str
        The fact claim to verify
    fact_id : str
        Identifier for the fact
    cited_source_numbers : List[int]
        Citation numbers used for this fact
    citation_to_source : Dict[int, str]
        Mapping of citation numbers to source text
    original_facts : Dict[str, None]
        Original entity facts for context
        
    Returns
    -------
    FactVerificationResult
        Evaluation result with accuracy assessment
    """
    langfuse_handler = langfuse_context.get_current_langchain_handler()

    # Set up a parser + inject instructions into the prompt template.
    parser = PydanticOutputParser(pydantic_object=FactVerificationResult)

    formatted_sources = ""
    for citation_num in cited_source_numbers:
        source_text = citation_to_source.get(citation_num, "Source not found")
        formatted_sources += f"[{citation_num}]: {source_text}\n\n"
    
    formatted_original_facts = "\n".join([f"- {key}" for key in original_facts.keys()])

    values = {
        "original_facts": formatted_original_facts,
        "fact": fact,
        "fact_id": fact_id,
        "cited_sources": formatted_sources.strip(),
    }

    prompt = PromptTemplate(
        template=LLM_JUDGE_PROMPT,
        input_variables=["original_facts", "fact", "fact_id", "cited_sources"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )

    chain = prompt | llm | parser

    return await chain.ainvoke(values, config={"callbacks": [langfuse_handler]})


async def evaluate_entity_citations(
    evaluation_file_path: str,
    llm: Runnable,
) -> EvaluationReport:
    """
    Evaluate all citations for an entity.
    
    Parameters
    ----------
    evaluation_file_path : str
        Path to the entity evaluation JSON file
    model : str
        OpenAI model to use for evaluation
        
    Returns
    -------
    EvaluationReport
        Complete evaluation report
    """
        # Load evaluation data
    with open(evaluation_file_path, 'r') as f:
        eval_data = json.load(f)
    
    entity_name = eval_data['entity_name']
    facts = eval_data['facts']
    sources = eval_data['sources']
    
    # Create citation to source mapping
    citation_to_source = {
        int(num): source_data['text'] 
        for num, source_data in sources.items()
    }
    
    # Create original facts dict (you may need to adjust this based on your data)
    original_facts = {
        f"Entity: {entity_name}": None
    }
    
    # Evaluate each fact
    tasks = []
    for fact_data in facts:
        if fact_data['verification_status'] == 'verified':
            task = await llm_judge(
                llm=llm,
                fact=fact_data['claim'],
                fact_id=fact_data['fact_id'],
                cited_source_numbers=fact_data['validated_sources'],
                citation_to_source=citation_to_source,
                original_facts=original_facts
            )
            tasks.append(task)
    results = await asyncio.gather(*tasks)
    
    # Calculate metrics
    accurately_cited = sum(1 for r in results if r.is_accurately_cited)
    
    report = EvaluationReport(
        entity_name=entity_name,
        evaluation_date=dt.now().isoformat(),
        total_facts=len(results),
        accurately_cited=accurately_cited,
        fact_results=results
    )
    
    return report


async def run_evaluation(evaluation_folder: str, llm: Runnable, batch_size: int = 10) -> List[EvaluationReport]:
    """Run evaluation on all entity files in the folder in batches."""
    
    eval_path = Path(evaluation_folder)
    eval_files = list(eval_path.glob("*_facts.json"))
    
    print(f"Found {len(eval_files)} files to evaluate")
    
    # Create tasks for all files
    async def process_file(eval_file):
        report = await evaluate_entity_citations(str(eval_file), llm)
        
        # Save individual report
        output_file = eval_path / "judger" / f"{eval_file.stem}_judge_report.json"
        if not output_file.parent.exists():
            output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w') as f:
            json.dump(report.model_dump(), f, indent=2)
        
        print(f"  {eval_file.name} - Accuracy: {report.accurately_cited}/{report.total_facts}")
        return report
    
    # Process files in batches
    successful_reports = []
    failed = []
    
    for i in range(0, len(eval_files), batch_size):
        batch = eval_files[i:i + batch_size]
                
        reports = await asyncio.gather(
            *[process_file(eval_file) for eval_file in batch],
            return_exceptions=True
        )
        
        # Separate successful and failed
        for report in reports:
            if isinstance(report, Exception):
                failed.append(report)
            else:
                successful_reports.append(report)
    
    if failed:
        print(f"\nFailed evaluations: {len(failed)}")
        for error in failed:
            print(f"  - {error}")
    
    print(f"\nTotal successful: {len(successful_reports)}/{len(eval_files)}")
    
    return successful_reports