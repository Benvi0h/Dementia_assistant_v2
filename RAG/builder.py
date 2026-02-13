from pydantic import BaseModel
import numpy as np

class DocumentProcessBuilder(BaseModel):
    document : Field() 
