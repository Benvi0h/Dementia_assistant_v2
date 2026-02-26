from pydantic import BaseModel 
from typing import List

import os
import yaml

from RAG.Resources.resource_manager import settings


DATA_INDEX_CONFIG_PATH = ""
EMBEDDING_INDEX_CONFIG_PATH = ""

class ElasticsearchConfig(BaseModel):
    url: str


class VectorStoreConfig(BaseModel):
    index: str
    text_field: str
    vector_field: str
    batch_size: int
    distance_strategy: str


class EmbeddingConfig(BaseModel):
    model_name: str
    token: str


class InferenceConfig(BaseModel):
    node_post_processor: str


class LLMConfig(BaseModel):
    model: str
    temperature: float
    num_predict: int


class AppConfig(BaseModel):
    elasticsearch: ElasticsearchConfig
    vector_store: VectorStoreConfig
    embedding: EmbeddingConfig
    inference: InferenceConfig
    llm: LLMConfig

app_config = AppConfig(
    elasticsearch ={
        "url": settings.elastic_search.url,
    },
    vector_store  ={
        "index": settings.vector_store_config.index,
        "text_field": settings.vector_store_config.text_field,
        "vector_field": settings.vector_store_config.vector_field,
        "batch_size": settings.vector_store_config.batch_size,
        "distance_strategy": settings.vector_store_config.distance_strategy,
    },
    embedding={
        "model_name": settings.inference_service.embedding_model,
        "token": settings.huggingface.token,
    },
    inference={
        "node_post_processor": settings.inference_service.node_post_processor,
    },
    llm={
        "model": settings.llm_config.model,
        "temperature": settings.llm_config.temperature,
        "num_predict": settings.llm_config.num_predict,
    }
)
