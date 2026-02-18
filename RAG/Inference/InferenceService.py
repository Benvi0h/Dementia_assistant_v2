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

class InferenceDc(BaseModel):
    es_client : Elasticsearch = ElasticClientProvider().elastic_client()
    task_type : Optional[str] = ""

    model_config = ConfigDict(arbitrary_types_allowed=True) 

class InferenceSevice(InferenceDc):
    inference_ep  = None
    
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
        client.indices.delete(index="cohere-movie-embeddings", ignore_unavailable=True)
        client.indices.create(
            index=settings.embedding_index.index,
            settings={"index": {"default_pipeline": "cohere_embeddings"}},
            mappings={
                "properties": {
                    "plot_embedding": {
                        "type": "dense_vector",
                        "dims": 1024,
                        "element_type": "byte",
                    },
                    "plot": {"type": "text"},
                }
            },
        )        


