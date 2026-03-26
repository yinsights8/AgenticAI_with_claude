"""
This is the main entry point for the research agent.
It uses the research_agent graph to answer questions.
"""

from research_agent_src.graph import research_agent


def run(query: str):
    print(f"\n{'='*55}")
    print(f"[run] Research Agent Starting...")
    print(f"{'='*55}")
    
    
    # Initial state — only query is set; everything else is empty
    initial_state = {
        "query":          query,
        "thoughts":       "",
        "search_results": [],
        "sources_used":   0,
        "calculation_results": 0.0,
        "report":         "",
        "steps":          0,
    }

    # Run the graph — it handles the loop for us now!
    final_state = research_agent.invoke(initial_state)

    print(f"\n{'='*55}")
    print("FINAL REPORT")
    print(f"{'='*55}")
    print(final_state["report"])
    
    print(f"\n[run] Completed in {final_state['steps']} steps | "
          f"{final_state['sources_used']} sources found")

    return final_state["report"]


if __name__ == "__main__":
    run("What are the best AI agent frameworks in 2025? and what is 80 * 50 ?")