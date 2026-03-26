from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from .state import ResearchState
from .tools import web_search
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(
    base_url=os.getenv("LOCAL_OLLAMA_URL"),
    api_key="ollama",
    model="llama3.2:3b",
)


#================ Node 1: Planner ================
# this planner Decides shoud it search for more results or do i have enought ?
def planner_node(state: ResearchState):
    """
    The brain. Looks at what we have so far and decides:
    - what to search next, OR
    - that we have enough to write the report
    """
    
    print(f"\n[Planner] Step {state['steps'] + 1}")

    # Format previous results for the LLM to read
    resutls_text = ""
    if state["search_results"]:
        for i, r in enumerate(state["search_results"],1):
            resutls_text += f"\n[{i}] {r['title']}\n{r['content']}\n"
    else:
        results_text = "No Searches done yet."

    messages = [
        SystemMessage(content="""
        You are a research planning agent. 
        Decide the Next step: 
        - if you need more info: repond with ONLY exactly: SEARCH: <your search query> with no extra text
        - if you have enough info: respond with ONLY exactly: DONE
        - if you need to calculate something: respond with ONLY exactly: CALCULATE: <your calculation> with no extra text
        """),
        HumanMessage(content=f"""
        Research Topic: {state['query']}
        
        Information gathered so far:
        {results_text}
        What should we do next?
        """)
    ]

    response = llm.invoke(messages)
    thought = response.content.strip()
    print(f" [Planner] says: {thought}")

    return {
        "thoughts": thought,
        "steps": state["steps"] + 1
    }


# ============== NODE 2: SEARCH ==============
# Runs the actual web search and adds results to state
def search_node(state: ResearchState):
    """
    Extracts the search query from the planner's thought
    and runs a real web search.
    """
    thought = state["thoughts"]
    sources_used = state["sources_used"]  

    query = thought.replace("SEARCH:", "").strip()
    print(f" [Search] Searching for: {query}")

    results = web_search(query)
    sources_used += len(results)
    return {"sources_used": sources_used}


# ============== NODE 3: CALCULATE ==============
def calculate_node(state: ResearchState):
    """
    Extracts calculation from planner and runs it.
    """
    thought = state["thoughts"]
    expression = thought.replace("CALCULATE:", "").strip()
    
    print(f" [Calculator] Evaluating: {expression}")
    result = calculate(expression)
    
    print(f" [Calculator] Result: {result}")
    return {"thoughts": f"Calculation result: {result}"}


# ==================== NODE 4: WRITER ========================
# Reads all search results and writes the final report
def writer_node(state: ResearchState) -> dict:
    """
    Takes all gathered search results and writes
    a clean, structured research report.
    """

    print("\n[Writer] Writing final report...")
    # Format all results
    all_results = ""
    for i, r in enumerate(state["search_results"], 1):
        all_results += f"\n[Source {i}] {r['title']}\nURL: {r['url']}\n{r['content']}\n"

    messages = [
        SystemMessage(content="""You are an expert research writer.
            Write a clear, well-structured report in markdown format.
            Include these sections:
            # Research Report: <topic>
            ## Summary (2-3 sentences)
            ## Key Findings (bullet points)
            ## Sources (numbered list with URLs)
            Be factual. Only use the provided sources."""),
        HumanMessage(content=f"""
            Topic: {state['query']}

            Sources:
            {all_results}

            Write the research report now.""")
    ]

    response = llm.invoke(messages)
    print("  [Writer] Report written!")
    return {"report": response.content}