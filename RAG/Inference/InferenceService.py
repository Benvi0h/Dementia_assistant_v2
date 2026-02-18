import logging
import yaml
from pathlib import Path
import os

from elasticsearch import Elasticsearch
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
    
    def create_inference_endpoint(self):
        self.inference_ep = self.es_client.inference.put(
            task_type=settings.inference_service.service,
            inference_id=settings.inference_service.inference_id,
            inference_config={
                "service": settings.inference_service.service,
                "service_settings": {
                    "api_key": settings.inference_service.api_key,
                    "url": settings.inference_service.url
                }
            },
        )
    def create_injestion_pipeline(self):
        inference_ijp = self.es_client.ingest.put_pipeline(
            id=settings.inference_service.inference_id,            
            description="Ingest pipeline for Cohere inference.",
            processors=[
                {
                    "inference": {
                        "model_id": "hugging_face_embeddings",
                        "input_output": {
                        "input_field": "content",
                        "output_field": "content_embedding"
                        }
                    }
}            ],
        )

    def create_embedding_index(self):

        try:
            with open(os.path.join(BASE_DIR,settings.embeddings_index.path), 'r') as file:
                map_set_configs = yaml.safe_load(file)
            logger.info(f"embedding config : {map_set_configs}") 

        except Exception as e:
            logger.error(f"File was unable to open : {e}")

        self.es_client.indices.create(
            index=settings.embeddings_index.index,
            settings=map_set_configs["embeddings_config"]["settings"],
            mappings=map_set_configs["embeddings_config"]["mappings"],
        )        


