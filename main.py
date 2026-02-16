from elasticsearch import Elasticsearch
from langchain.agents import create_agent
from RAG.DocumentStore.DocumentService import DocumentPutGetSevice

from RAG.Resources.resource_manager import settings

#def __main__():
#   pass
obj = DocumentPutGetSevice(elastic_search_client=Elasticsearch(settings.elastic_search.url))
print(obj.connect_to_db())
print(obj.create_indices())
