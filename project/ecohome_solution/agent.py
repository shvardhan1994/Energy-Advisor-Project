import os
from datetime import datetime
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, AIMessage
from langgraph.prebuilt import create_react_agent
from tools import TOOL_KIT

load_dotenv()


class Agent:
    def __init__(self, instructions:str, model:str="gpt-4o-mini"):

        # Initialize the LLM
        llm = ChatOpenAI(
            model=model,
            temperature=0.0,
            base_url="https://openai.vocareum.com/v1",
            api_key="voc-5O7eaoZycAYFfmxOLFs5i87qB74OZSRk5pduDdnq3yIxgW"
        )

        # Create the Energy Advisor agent
        self.graph = create_react_agent(
            name="energy_advisor",
            prompt=SystemMessage(content=instructions),
            model=llm,
            tools=TOOL_KIT,
        )

    def invoke(self, question: str, context:str=None) -> str:
        """
        Ask the Energy Advisor a question about energy optimization.
        
        Args:
            question (str): The user's question about energy optimization
            context (str): Extra context, e.g. "Location: San Francisco, CA"
        
        Returns:
            dict: The agent state; response["messages"][-1].content is the advisor's answer
        """
        if not question or not question.strip():
            return {
                "messages": [AIMessage(content="Please ask a question about your energy usage.")],
                "error": "Empty question",
            }

        # Context awareness: always include the current date so the agent can resolve
        # "tomorrow", "Wednesday" or "last week" and query the database with real dates
        context_text = f"Current date and time: {datetime.now().strftime('%A, %Y-%m-%d %H:%M')}"
        if context:
            context_text += f"\n{context}"

        messages = [
            ("system", context_text),
            ("user", question),
        ]
        
        # Get response from the agent
        try:
            response = self.graph.invoke(
                input= {
                    "messages": messages
                },
                config={"recursion_limit": 25},
            )
            return response
        except Exception as e:
            error = f"{type(e).__name__}: {str(e)}"
            return {
                "messages": [AIMessage(content=f"Sorry, I could not complete this request. ({error})")],
                "error": error,
            }

    def get_agent_tools(self):
        """Get list of available tools for the Energy Advisor"""
        return [t.name for t in TOOL_KIT]