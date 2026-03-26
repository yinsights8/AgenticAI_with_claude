from typing import TypedDict, List, Optional, Annotated
import operator

class ResearchState(TypedDict):
    # input from the user 
    query: str

    # LLM internal reasoning
    thoughts:str

    # Search results accumulated - we use operator.add
    # so each node APPENDS to the list instead of replacing it
    #  it means every node that returns search_results adds to the list rather than overwriting it.
    search_results: Annotated[List[str], operator.add]

    # Final report — written once at the end
    report: str

   # Safety counter — prevents infinite loops
    steps: int

    # sources used 
    sources_used: int

    calculation_results: float