from langgraph.graph import StateGraph, START, END
from .state import ResearchState
from .nodes import planner_node, search_node, writer_node, calculate_node


MAX_STEPS = 5 # set a limit safty

# ============== ROUTING FUNCTION ==============
# This is the "conditional edge" — reads state, returns next node name

def route_after_planner(state: ResearchState) -> str:
    """
    Reads the planner's thought and decides where to go next.
    Returns the NAME of the next node as a string.
    """

    thought = state["thoughts"]
    steps = state["steps"]

    # Safety check first
    if steps >= MAX_STEPS:
        print(f"  [Router] Max steps reached — forcing report")
        return "writer"

    # Did planner say DONE or SEARCH?
    if "SEARCH:" in thought:
        return "search"
    elif "CALCULATE:" in thought:
        return "calculate"
    else:
        return "writer"
    
# ==================== BUILD THE GRAPH ========================
def build_research_graph():
    # 1. Create the graph with our State schema
    graph = StateGraph(ResearchState)

    # 2. Add all nodes
    graph.add_node("planner", planner_node)
    graph.add_node("search",  search_node)
    graph.add_node("calculate",  calculate_node)
    graph.add_node("writer",  writer_node)

    # 3. Add fixed edges
    graph.add_edge(START,    "planner")   # always start with planner
    graph.add_edge("search", "planner")   # after search → back to planner
    graph.add_edge("calculate", "planner") # after calculate → back to planner
    graph.add_edge("writer", END)         # after writing → done

    # 4. Add conditional edge from planner
    graph.add_conditional_edges(
        "planner",              # FROM this node
        route_after_planner,    # USE this function to decide
        {
            "search": "search", # if function returns "search" → go to search
            "writer": "writer"  # if function returns "writer" → go to writer
        }
    )
    # graph.add_edge("planner", "writer")

    # 5. Compile — this validates your graph and returns a runnable
    return graph.compile()


# Create the runnable agent
research_agent = build_research_graph()