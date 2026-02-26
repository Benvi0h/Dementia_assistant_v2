from elasticsearch import Elasticsearch
from langchain.agents import create_agent
from RAG.DocumentStore.DocumentService import DocumentPutGetSevice

from RAG.Resources.resource_manager import settings
from RAG.Inference.InferenceService import InferenceSevice
from huggingface_hub import login
import os

login(token = settings.huggingface.token)

filelist = [os.path.join("./RAG/PDFdir",file) for file in os.listdir("./RAG/PDFdir")]
print(f"Filelist : {filelist}")
obj = DocumentPutGetSevice(file_list = filelist)
print(obj.connect_to_db())
print(obj.create_indices())
print(obj.update_index_store( index = "patient_fam_memories"))
#docs = obj.get_documents_from_index(index = "patient_fam_memories")

obj2 = InferenceSevice(document_service = obj)


print(obj2.create_injestion_pipeline())
#print(obj2.create_vector_store())
#print(obj2.injest_data())

print(obj2.query_vector_store("Parallel processing."))





