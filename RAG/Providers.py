from dependency_injector import providers, containers
from elasticsearch import Elasticsearch

from RAG.Resources.resource_manager import settings

from langchain_community.document_loaders import PyPDFLoader

class ElasticClientProvider(containers.DeclarativeContainer):
    elastic_client : providers.Singleton = providers.Singleton(Elasticsearch, 
                                                               hosts = [settings.elastic_search.url]) 

class PypdfLoaderContainer(containers.DeclarativeContainer):
    pdf_loader : providers.Factory = providers.Factory(PyPDFLoader)

