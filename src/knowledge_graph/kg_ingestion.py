import os
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from grafa.client import GrafaClient, GrafaConfig
from dotenv import load_dotenv

load_dotenv()

"POC ----  MODULE NOT IN USE"
"""Module for knowledge graph ingestion using Grafa."""

import logging
import warnings

for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

logging.getLogger('neo4j.notifications').setLevel(logging.WARNING)

def create_grafa_client(grafa_config: GrafaConfig) -> GrafaClient:
    """ Create and return a Grafa client using the provided configuration. """
    client = await GrafaClient.from_yaml(
            yaml_path="/Users/Pablo.Vargas2/Documents/referenced-pablo/src/knowledge_graph/kg_schema.yaml",
            db_name="sphinx_db",  
            grafa_config=grafa_config,
        )
    return client


def ingest_files_to_kg(directory_path: str, grafa_config: GrafaConfig, grafa_client: GrafaClient):
    """
    Ingest files from a directory into the knowledge graph.

    Args:
        directory_path (str): Path to the directory containing files to ingest.
        grafa_config (GrafaConfig): Configuration for Grafa client.
    """
    grafa_client.create(
        db_name="sphinx_db",  
        grafa_config=grafa_config
    )

    for root, _, files in os.walk(directory_path):
        for file in files:
            file_path = os.path.join(root, file)
            logging.info(f'Ingesting file: {file_path}')
            try:
                client.ingest_file(
                    document_name=file,
                    document_path=file_path,
                    context=f"Profile of {file}",
                    author="Sphinx Team",
                )
                logging.info(f'Successfully ingested: {file_path}')
            except Exception as e:
                logging.error(f'Error ingesting {file_path}: {e}')


if __name__ == "__main__":
    grafa_config = GrafaConfig(
        host=os.getenv("GRAFA_HOST"),
        username=os.getenv("GRAFA_USERNAME"),
        password=os.getenv("GRAFA_PASSWORD"),
    )

    grafa_client = create_grafa_client(grafa_config)

    directory_path = "/path/to/your/documents"
    ingest_files_to_kg(directory_path, grafa_config, grafa_client)