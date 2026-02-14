from langchain.agents import create_agent
from RAG.DocumentStore.DocumentService import DocumentPutGetSevice
#def __main__():
#   pass
obj = DocumentPutGetSevice()
print(obj.connect_to_db())
