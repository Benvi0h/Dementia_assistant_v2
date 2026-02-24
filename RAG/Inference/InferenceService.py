import logging
from llama_index.core.postprocessor import SentenceTransformerRerank
from pathlib import Path
import yaml
import os
from typing import List

from RAG import Providers
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer
from llama_index.vector_stores.elasticsearch import ElasticsearchStore
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core import get_response_synthesizer, Document
from llama_index.core.schema import TransformComponent
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from huggingface_hub import login

from typing import Optional, ClassVar
#from RAG.Resouces.resource_manager import settings
from pydantic import BaseModel, ConfigDict, PrivateAttr

from RAG.Resources.resource_manager import settings
from RAG.Providers import ElasticClientProvider
from RAG.DocumentStore.DocumentService import DocumentPutGetSevice

BASE_DIR = Path(__file__).resolve().parent.parent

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
    document_service : DocumentPutGetSevice     
    model_config = ConfigDict(arbitrary_types_allowed=True) 

class InferenceSevice(InferenceDc):
    _embedding_model : HuggingFaceEmbedding = PrivateAttr(default_factory = lambda:HuggingFaceEmbedding(settings.inference_service.embedding_model,
                                          token = settings.huggingface.token))
    _vector_store : ElasticsearchStore = PrivateAttr(default_factory = lambda :Providers.ElasticVectorStoreProvider().vector_store())     
    _node_post_processor : SentenceTransformerRerank = PrivateAttr(default_factory = lambda:SentenceTransformerRerank(model=settings.inference_service.node_post_processor, top_n=3))
    pipeline : Optional[IngestionPipeline] = None
    elastic_search_client : Elasticsearch = ElasticClientProvider().elastic_client()
    vector_index_configs : List = []

    def create_injestion_pipeline(self):
        try:
            self.pipeline = IngestionPipeline(
                transformations = [self._embedding_model],
                vector_store = self._vector_store
            )        
        except Exception as e:
            logger.error(f"Failed to create Injestion pipeline : {e}")
        return self.pipeline

    def create_vector_store(self):
        elastic_indices = self.elastic_search_client.indices.get_alias()
        index_config_path = settings.vector_store_config.config_path
        
        try :
            with open(os.path.join(BASE_DIR, index_config_path), "r") as file:
                index_configs = yaml.safe_load(file)
            
            for index_key, index_conf in index_configs.items():
                index = index_conf["name"]  
                self.vector_index_configs.append(index_conf) 

                if index not in elastic_indices:
                    self.elastic_search_client.indices.create(
                        index = index,
                        settings = index_conf["settings"],
                        mappings = index_conf["mappings"]
                    )
                    logger.info(f"The index {index} was created.")
                logger.info(f"The index {index} already exists.")

            logger.info("\n") 
            logger.info("-"*30) 

        except Exception as e:
            logger.error(f"Vector index creation error : {e}") 


    def injest_data(self):
        try:
            if not self.pipeline:
                self.create_injestion_pipeline()
            
            batch = []
            index_config_path :str = settings.index_config_path.path
            with open(os.path.join(BASE_DIR, index_config_path), "r") as file:
                index_config = yaml.safe_load(file)

            logger.info(f"INDEX NAME :{index_config}")

            for doc in self.document_service.get_documents_from_index(index = index_config['patient_fam_memories']["name"]): 
                logger.info(doc)
                llama_doc = Document(
                        text= doc["content"],
                        metadata= doc.get("metadata", {})
                    )

                batch.append(llama_doc)
                if len(batch) >= 100:
                    self.pipeline.run(documents=batch)
                    batch.clear()
            if batch:
                self.pipeline.run(documents=batch)
            logger.info("Sucessfully injested embeddings")
            return self.pipeline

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

