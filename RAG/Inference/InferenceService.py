import logging
from llama_index.core.postprocessor import SentenceTransformerRerank
from pathlib import Path
from llama_index.core.vector_stores.types import VectorStoreQueryMode
import yaml
import os
from typing import List

from RAG import Providers
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer
from llama_index.vector_stores.elasticsearch import ElasticsearchStore, AsyncDenseVectorStrategy
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core import get_response_synthesizer, Document, VectorStoreIndex
from llama_index.core.schema import TransformComponent
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from huggingface_hub import login

from typing import Optional
#from RAG.Resouces.resource_manager import settings
from pydantic import BaseModel, ConfigDict, Field

from RAG.Resources.resource_manager import settings
#from RAG.Providers import ElasticClientProvider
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
    #es_client : Elasticsearch = ElasticClientProvider().elastic_client()
    task_type : Optional[str] = None 
    document_service : DocumentPutGetSevice     
    model_config = ConfigDict(arbitrary_types_allowed=True) 

class InferenceService(InferenceDc):

    embedding_model : HuggingFaceEmbedding 
    vector_store : ElasticsearchStore 
    node_post_processor : SentenceTransformerRerank 
    vector_index : VectorStoreIndex 
    
    pipeline: Optional[IngestionPipeline] = None
    vector_index_configs: List = Field(default_factory=list)

    elastic_search_client : Elasticsearch 


    def create_vector_store(self):
        elastic_indices = self.elastic_search_client.indices.get_alias()
        index_config_path = settings.vector_store_config.config_path
        
        try :
            with open(os.path.join(BASE_DIR, index_config_path), "r") as file:
                index_configs = yaml.safe_load(file)
            
            for index_key, index_conf in index_configs.items():
                index = index_conf["name"]  
                self.vector_index_configs.append(index_conf) 
                
                #Vector store already injected, this block is just in case if anything fails in betweeen.
                if index not in elastic_indices:
                    self.vector_store = ElasticsearchStore(
                        index_name=settings.vector_store_config.index,
                        es_url= settings.elastic_search.url,
                        text_field="conversation",
                        vector_field="conversation_embeddings",
                        retrieval_strategy=AsyncDenseVectorStrategy(),
                    )
                    self.vector_index = VectorStoreIndex.from_vector_store(vector_store=self.vector_store,
                                                                           embed_model=self.embedding_model)
        
                    logger.info(f"The index {index} was created.")
                logger.info(f"The index {index} already exists.")

            logger.info("\n") 
            logger.info("-"*30) 

        except Exception as e:
            logger.error(f"Vector index creation error : {e}") 


    def create_injestion_pipeline(self):
        try:
            self.create_vector_store()
            self.pipeline = IngestionPipeline(
                transformations = [self.embedding_model],
                vector_store = self.vector_store
            )        
        except Exception as e:
            logger.error(f"Failed to create Injestion pipeline : {e}")
        return self.pipeline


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
    
    

    def query_vector_index(self, query : str):
        try:
            if self.vector_index:
                retriever = VectorIndexRetriever(
                        index = self.vector_index,
                        similarity_top_k=10,
                        vector_store_query_mode =VectorStoreQueryMode.DEFAULT 
                    )
                response = retriever.retrieve(query)
            else:
                response = "Vector index not initialized."
            return response

        except Exception as e:
            logger.error(f"The RAG query could not be processed : {e}")

