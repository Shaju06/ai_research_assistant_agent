from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.tools import tool

web_search = TavilySearchResults(
    max_results=3,
    description="Search the web for current, real-time information on any topic",
)


notes = []  # simple in-memory storage for now


@tool
def save_note(note: str) -> str:
    """
    Save an important note or research finding for later reference.
    Use this when you find important information worth remembering.
    """
    notes.append(note)
    return f"Note saved. Total notes: {len(notes)}"


@tool
def get_notes() -> str:
    """
    Retrieve all saved research notes.
    Use this when the user asks what you have found or saved so far.
    """
    if not notes:
        return "No notes saved yet."
    return "\n".join(f"{i + 1}. {note}" for i, note in enumerate(notes))


def get_tools():
    return [web_search, save_note, get_notes]
