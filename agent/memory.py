from langchain_core.messages import AIMessage, HumanMessage, SystemMessage


def get_system_prompt():
    """
    SystemMessage = instructions you give the LLM about how to behave.
    This is sent with EVERY conversation call.
    """
    return SystemMessage(
        content="""
        You are a helpful AI research assistant.
        You remember everything discussed in the conversation.
        When asked to research a topic, be thorough and clear.
        Always be honest if you don't know something.
    """
    )


class ConversationMemory:
    """
    Stores the full conversation history.

    Three types of messages in LangChain:
    - SystemMessage  → instructions to the LLM (not visible to user)
    - HumanMessage   → what the user says
    - AIMessage      → what the LLM replies
    """

    def __init__(self):
        self.history = [get_system_prompt()]

    def add_user_message(self, message: str):
        """Call this every time user sends a message"""
        self.history.append(HumanMessage(content=message))

    def add_ai_message(self, message: str):
        """Call this every time LLM replies"""
        self.history.append(AIMessage(content=message))

    def get_history(self):
        """Returns full history — this is what we send to LLM"""
        return self.history

    def print_history(self):
        """Helper to see what's in memory — useful for debugging"""
        for msg in self.history:
            label = type(msg).__name__
            print(f"[{label}]: {msg.content}\n")
