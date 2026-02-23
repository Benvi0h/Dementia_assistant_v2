from RAG.Providers import LLMProvider 
from ToolRegistry import ToolRegistry

from pydantic import BaseModel, ConfigDict, field_validator

from RAG.Resources.resource_manager import settings
from langchain.messages import HumanMessage, SystemMessage
from langchain.agents import create_agent

from typing import List
import logging


logger = logging.getLogger(__name__)

class LLMService():
    llm : LLMProvider = LLMProvider.llm()
    llm_assistant_prompt : str = ""
    tools : List = ToolRegistry.tools 

    def create_react_agent(self, query : str):
        human_message =  HumanMessage(query)
        try:
            with open(settings.prompts.assistant, "r") as f:
                llm_assistant_prompt = f.read() 
        except Exception as e:
            logger.error(f"The System Prompt for the main assistant cannot be accessed : {e}")
        system_message = SystemMessage(llm_assistant_prompt)
        messages = [human_message, system_message]

        agent = create_agent(
            model = self.llm,
            messages = messages,
            tools = self.tools
        )
        return agent

    def llm_invoke(self, query : str):
        agent = self.create_react_agent(query)
        for chunk in agent.astream(query):
            print(chunk)
            print("\n")
