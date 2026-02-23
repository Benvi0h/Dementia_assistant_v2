from dependency_injector import providers, containers
from elasticsearch import Elasticsearch
from llama_index.vector_stores.elasticsearch import ElasticsearchStore
from RAG.Resources.resource_manager import settings
from langchain_ollama import OllamaLLM

from langchain_community.document_loaders import PyPDFLoader

class ElasticClientProvider(containers.DeclarativeContainer):
    elastic_client : providers.Singleton = providers.Singleton(Elasticsearch, 
                                                               hosts = [settings.elastic_search.url]) 

class PypdfLoaderContainer(containers.DeclarativeContainer):
    pdf_loader : providers.Factory = providers.Factory(PyPDFLoader)

class ElasticVectorStoreProvider(containers.DeclarativeContainer):
    vector_store : providers.Factory = providers.Factory(ElasticsearchStore,
                                                      index_name = settings.vector_store_config.index,
                                                      es_url = settings.vector_store_config.es_url, 
                                                      text_field= settings.vector_store_config.text_field, 
                                                      vector_field= settings.vector_store_config.vector_field, 
                                                      batch_size = settings.vector_store_config.batch_size,  
                                                      distance_strategy= settings.vector_store_config.distance_strategy
                                                      )

class PypdfLoaderProvider(containers.DeclarativeContainer):
    file_path : str = providers.Dependency() 
    pdf_loader : providers.Factory = providers.Factory(PyPDFLoader,
                                file_path = file_path)

class LLMProvider(containers.DeclarativeContainer):
    llm : providers.Factory = providers.Factory(OllamaLLM,
                                                model=settings.llm_config.model,
                                                temperature=settings.llm_config.temperature,
                                                num_predict=settings.llm_config.num_predict,)
