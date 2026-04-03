from agent.graph import build_graph
from agent.memory import ConversationMemory

graph = build_graph()
memory = ConversationMemory()


print("AI Research Assistant — Powered by LangGraph\n")
print("Commands: 'quit' to exit, 'history' to see memory\n")

while True:
    user_input = input("You: ").strip()

    if user_input.lower() == "quit":
        print("Bye!")
        break

    if user_input.lower() == "history":
        memory.print_history()
        continue

    memory.add_user_message(user_input)

    result = graph.invoke({"messages": memory.get_history()})

    final_response = result["messages"][-1].content

    memory.add_ai_message(final_response)

    print(f"\nAssistant: {final_response}\n")