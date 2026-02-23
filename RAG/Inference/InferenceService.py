import logging
from llama_index.core.postprocessor import SentenceTransformerRerank
from pathlib import Path

from RAG import Providers
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer
from llama_index.vector_stores.elasticsearch import ElasticsearchStore
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core import get_response_synthesizer
from llama_index.core.schema import TransformComponent

from huggingface_hub import login

from typing import Optional, ClassVar
#from RAG.Resouces.resource_manager import settings
from pydantic import BaseModel, ConfigDict, PrivateAttr

from RAG.Resources.resource_manager import settings
from RAG.Providers import ElasticClientProvider

login(token = settings.huggingface.token)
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
    _embedding_model : SentenceTransformer = PrivateAttr(default_factory = lambda:SentenceTransformer(settings.inference_service.embedding_model,
                                          token = settings.huggingface.token))
    _vector_store : ElasticsearchStore = PrivateAttr(default_factory = lambda :Providers.ElasticVectorStoreProvider().vector_store())     
    _node_post_processor : SentenceTransformerRerank = PrivateAttr(default_factory = lambda:SentenceTransformerRerank(model=settings.inference_service.node_post_processor, top_n=3))
    pipeline : Optional[IngestionPipeline] = None

    def create_injestion_pipeline(self):
        try:
            self.pipeline = IngestionPipeline(
                transformations = [TransformComponent(
                    model_type=type(self._embedding_model),
                    input_value=self._embedding_model,
                    input_type=type(self._embedding_model)
                )],
                vector_store = self._vector_store
            )        
        except Exception as e:
            logger.error(f"Failed to create Injestion pipeline : {e}")
        return self.pipeline

    def injest_data(self, documents):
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
                index=settings.vector_store_config.index,
                similarity_top_k=10,
            )
            response_synthesizer = get_response_synthesizer()
            query_engine = RetrieverQueryEngine(
                retriever=retriever,
                response_synthesizer=response_synthesizer,
                node_postprocessors=[self.node_post_processor],
            )
            response = query_engine.query(query)
            return response

        except Exception as e:
            logger.error(f"The RAG query could not be processed : {e}")

