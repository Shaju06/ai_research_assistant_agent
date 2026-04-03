import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()


def get_llm():
    """
    Return an instance of the Groq LLM.

    ChatGroq automatically reads GROQ_API_KEY from environment.
    model: llama-3.3-70b-versatile is free and very powerful.
    temperature: 0 means deterministic (same input = same output)
                 1 means creative/random. For an agent, 0 is better.
    """

    return ChatGroq(
        model=os.getenv("LLM_MODEL", "llama-3.3-70b-versatile"), temperature=0
    )
