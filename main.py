from elasticsearch import Elasticsearch
from langchain.agents import create_agent
from RAG.DocumentStore.DocumentService import DocumentPutGetSevice

from RAG.Resources.resource_manager import settings
from RAG.Inference.InferenceService import InferenceSevice
#def __main__():
#   pass
import os

filelist = [os.path.join("./RAG/PDFdir",file) for file in os.listdir("./RAG/PDFdir")]
obj = DocumentPutGetSevice(file_list = filelist)
print(obj.connect_to_db())
print(obj.create_indices())

obj2 = InferenceSevice()
print(obj2.create_embedding_index())
