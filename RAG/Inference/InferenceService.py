import logging
import yaml
from pathlib import Path
import os

from RAG import Providers
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer
from llama_index.vector_stores import ElasticsearchStore
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine

from typing import Optional
#from RAG.Resouces.resource_manager import settings
from pydantic import BaseModel, ConfigDict, field_validator

from RAG.Resources.resource_manager import settings
from RAG.Providers import ElasticClientProvider

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)

BASE_DIR = Path(__file__).resolve().parent.parent

class InferenceDc(BaseModel):
    es_client : Elasticsearch = ElasticClientProvider().elastic_client()
    task_type : Optional[str] = None 
    
    model_config = ConfigDict(arbitrary_types_allowed=True) 

class InferenceSevice(InferenceDc):
    #inference_ep  = None
    embedding_model = SentenceTransformer(settings.inference_service.embedding_model)
    vector_store : ElasticsearchStore = Providers.ElasticVectorStoreProvider().vector_store()
    pipeline = None

    def create_injestion_pipeline(self):
        try:
            pipeline = IngestionPipeline(
                transformations = [self.embedding_model],
                vector_store = self.vector_store
            )        
        except Exception as e:
            logger.error(f"Failed to create Injestion pipeline : {e}")
        return pipeline

    def injest_data(self, pipeline, documents):
        try:
            if self.pipeline:
                pipe = self.pipeline.run(documents = documents)
            else:
                self.pipeline = self.create_injestion_pipeline()
                pipe = self.pipeline.run(documents = documents) 
            return pipe

        except Exception as e:
            logger.error(f"Failed to insert documents with exception : {e}")
    
    def query_vector_store(self, query : str):
        try:
            retriever = VectorIndexRetriever(
                index=index,
                similarity_top_k=10,
            )
            response_synthesizer = get_response_synthesizer()
            query_engine = RetrieverQueryEngine(
                retriever=retriever,
                response_synthesizer=response_synthesizer,
                node_postprocessors=[SentenceTransformerRerank(
                    model=settings.inference_service.embedding_model, 
                    top_n=3)],
            )
            response = query_engine.query(query)
            return response

        except Exception as e:
            logger.error(f"The RAG query could not be processed : {e}")

