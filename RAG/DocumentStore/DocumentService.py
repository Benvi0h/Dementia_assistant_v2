import logging
import yaml
from pathlib import Path
import os

from elasticsearch import Elasticsearch
from typing import List, Optional
#from RAG.Resouces.resource_manager import settings
from pydantic import BaseModel, ConfigDict, field_validator
from dependency_injector import containers, providers
from langchain_community.document_loaders import PyPDFLoader
from llama_index.core.postprocessor import SimilarityPostprocessor

from RAG.Providers import ElasticClientProvider
from RAG.Resources.resource_manager import settings

logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent.parent
PDF_BASE_DIR = Path(__file__).resolve().parent.parent

class PypdfLoaderContainer(containers.DeclarativeContainer):
    file_path : str = providers.Object("")
    pdf_loader : providers.Singleton = providers.Singleton(PyPDFLoader,
                                    file_path = file_path)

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
    #def __init__(self):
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

    

    def update_index_store(self, index : str | None):
        for file_path in self.file_list:

            loader = PypdfLoaderContainer()
            loader.file_path.override(file_path)
            document = loader.pdf_loader()
            resp = self.elastic_search_client.index(
                index=index,
                document=document)
            















