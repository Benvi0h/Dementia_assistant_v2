import logging
import yaml
from pathlib import Path
import os
from datetime import datetime

from elasticsearch import Elasticsearch
from typing import List, Optional
#from RAG.Resouces.resource_manager import settings
from pydantic import BaseModel, ConfigDict, field_validator

from RAG.Providers import ElasticClientProvider,PypdfLoaderProvider
from RAG.Resources.resource_manager import settings

logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent.parent
PDF_BASE_DIR = Path(__file__).resolve().parent.parent


class DocumentPutGetDc(BaseModel):
    elastic_search_client : Elasticsearch = ElasticClientProvider().elastic_client()
    file_list : List["str"]

    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    @field_validator("elastic_search_client")
    @classmethod
    def elastic_validator(cls, val):
        if not isinstance(val, Elasticsearch):
            logger.error(f"Incorrect Instantiation")
        
        return val

class DocumentPutGetSevice(DocumentPutGetDc):
    index_configs : Optional[List] = [] 
   
    def create_index_directories(self):
        for index in self.index_configs:
            os.mkdir(index)

    def connect_to_db(self):
        print(self.elastic_search_client)
        try:
            if self.elastic_search_client :
                logger.info("The client connection has been established.")
                 
            print(f"base_dir : {BASE_DIR}")

        except Exception as e:
            logger.error(f"Client connection error : {e}")

    def create_indices(self):
        elastic_indices = self.elastic_search_client.indices.get_alias()
        index_config_path = settings.index_config_path.path
        
        try :
            with open(os.path.join(BASE_DIR, index_config_path), "r") as file:
                index_configs = yaml.safe_load(file)

            for index in index_configs:

                self.index_configs.append(index) 
                
                if index not in elastic_indices:
                    self.elastic_search_client.indices.create(
                        index = index,
                        settings = index_configs[index]["settings"]
                    )
                    logger.info(f"The index {index} was created.")
                logger.info(f"The index {index} already exists.")

            logger.info("\n") 
            logger.info("-"*30) 

        except Exception as e:
            logger.error(f"Index creation error : {e}") 

    

    def update_index_store(self, index : str ):
        for file in self.file_list:

            loader = PypdfLoaderProvider()
            print(f"Trying to access file : {file}")
            documents = loader.pdf_loader().load_data(file = file)
            for document in documents:
                body = {
                    "content":document.text,
                    "metadata":document.metadata,
                    "created_at":datetime.utcnow()
                }
                resp = self.elastic_search_client.index(
                    index=index,
                    document=body)
            return resp 

    def get_documents_from_index(self, index : str):
        res_docs = [] 
        pit = self.elastic_search_client.open_point_in_time(index = index, keep_alive = "5m")
        pit_id = pit['id']
        
        search_after = None 
        try:
            while True:
                body = {
                    "size": 1000,
                    "pit": {
                        "id": pit_id,
                        "keep_alive": "5m"
                    },
                    "sort": [
                        {"created_at": "asc"},
                    ],
                    "query": {"match_all": {}}
                }
                
                if search_after:
                    body["search_after"] = search_after

                response = self.elastic_search_client.search(body = body)
                hits = response["hits"]['hits']

                if not hits:
                    break
                
                for doc in hits:
                    print(doc)
                    #res_docs.append(doc) 
                    yield doc["_source"]

                search_after = hits[-1]["sort"]

        finally:
            self.elastic_search_client.close_point_in_time(body = {"id":pit_id})
        return res_docs
        











