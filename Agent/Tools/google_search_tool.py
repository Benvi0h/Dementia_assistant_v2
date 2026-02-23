from pydantic import BaseClass, Field
from langchain.tools import tool

@tool
class GooogleSearchTool(BaseClass):
    des : str = "This is a tool to search for information not available in the database"
    query : str = Field(..., des = "The query to search for the topic.")
