from dependency_injector import providers, containers
from elasticsearch import Elasticsearch
from llama_index.vector_stores.elasticsearch import ElasticsearchStore, AsyncDenseVectorStrategy
from llama_index.core import get_response_synthesizer, Document, VectorStoreIndex
from llama_index.vector_stores.elasticsearch import (
    AsyncDenseVectorStrategy,
)

from RAG.Resources.resource_manager import settings
from langchain_ollama import OllamaLLM

from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.readers.file import PDFReader

from llama_index.embeddings.huggingface import HuggingFaceEmbedding

class InfrastructureContainer(containers.DeclarativeContainer):

    config = providers.Configuration()

    elastic_client = providers.Singleton(
        Elasticsearch,
        config.elasticsearch.url
    )

    pdf_loader = providers.Factory(PDFReader)

    vector_store = providers.Factory(
        ElasticsearchStore,
        index_name=config.vector_store.index,
        es_url=config.elasticsearch.url,
        text_field=config.vector_store.text_field,
        vector_field=config.vector_store.vector_field,
        batch_size=config.vector_store.batch_size,
        distance_strategy=config.vector_store.distance_strategy,
        retrieval_strategy=AsyncDenseVectorStrategy(),
    )

    embed_model = providers.Singleton(
        HuggingFaceEmbedding,
        model_name=config.embedding.model_name,
        token=config.embedding.token,
    )

    llm = providers.Factory(
        OllamaLLM,
        model=config.llm.model,
        temperature=config.llm.temperature,
        num_predict=config.llm.num_predict,
    )

    vector_index = providers.Singleton(
        VectorStoreIndex.from_vector_store,
        vector_store=vector_store,
        embed_model=embed_model,
    )
    
    node_post_processor = providers.Singleton(
        SentenceTransformerRerank,
        model=config.inference.node_post_processor,
        top_n=3,
    )   
