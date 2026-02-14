from elasticsearch import Elasticsearch
from RAG.Resouces.resource_manager import settings

class DocumentPutGetSevice():
    def __init__(self):
        self.elastic_search_instance : Elasticsearch | None = None  
        
    def connect_to_db(self):
        self.elastic_search_instance = Elasticsearch(settings.elastic_search.url)
        print(self.elastic_search_instance)
