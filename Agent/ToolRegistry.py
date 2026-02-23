from typing import List
from pydantic import BaseClass

from Tools.google_search_tool import GooogleSearchTool
class ToolRegistry(BaseClass):
    tools : List = [
        GooogleSearchTool
    ]
    
    
