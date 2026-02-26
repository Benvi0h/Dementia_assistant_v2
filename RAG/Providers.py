from dependency_injector import providers, containers
from elasticsearch import Elasticsearch
from llama_index.vector_stores.elasticsearch import ElasticsearchStore
from llama_index.core import get_response_synthesizer, Document, VectorStoreIndex
from RAG.Resources.resource_manager import settings
from langchain_ollama import OllamaLLM

from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.readers.file import PDFReader

from llama_index.embeddings.huggingface import HuggingFaceEmbedding

class InfrastructureContainer(containers.DeclarativeContainer):

    config = providers.Configuration()

    elastic_client : providers.Singleton = providers.Singleton(Elasticsearch, hosts = [config.elastic_search.url]) 

    pdf_loader : providers.Factory  = providers.Factory(PDFReader)

    vector_store : providers.Factory  = providers.Factory(ElasticsearchStore,
                                        index_name = config.vector_store_config.index,
                                        es_url = config.elastic_search.url, 
                                        text_field= config.vector_store_config.text_field, 
                                        vector_field= config.vector_store_config.vector_field, 
                                        batch_size = config.vector_store_config.batch_size,  
                                        distance_strategy= config.vector_store_config.distance_strategy
                                        )

    embed_model : providers.Singleton = providers.Singleton(
                                            HuggingFaceEmbedding,
                                            model_name=config.embedding.model_name,
                                            token=config.embedding.token,
                                        )  

    llm : providers.Factory  = providers.Factory(OllamaLLM,
                            model=config.llm_config.model,
                            temperature=config.llm_config.temperature,
                            num_predict=config.llm_config.num_predict)

    vector_index : providers.Singleton = providers.Singleton(VectorStoreIndex.from_vector_store, 
                                        vector_store = config.vector_store_config.vector_store,
                                        embed_model = config.vector_store_config.embed_model) 

    node_post_processor : providers.Singleton = providers.Singleton(SentenceTransformerRerank,
                                               model=settings.inference_service.node_post_processor, 
                                               top_n=3)
 

    
