from pydantic import BaseModel
from typing import List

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
    file_list : list
    index_configs : list
