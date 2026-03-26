from tavily import TavilyClient
from dotenv import load_dotenv
import os

load_dotenv()
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


def calculate(expression: str) -> str:
    """A real calculator tool."""
    print(f"  [Tool] calculate('{expression}')")
    try:
        return str(eval(expression))  # safe for simple math
    except Exception as e:
        return f"Error: {e}"


def web_search(query: str, max_results: int = 5, depth:str="basic") -> list[dict]:
    """
    Search the web for information on any topic and return clean results
    Each result has: title, url, content (snippet)
    """
    
    print(f"\n==> [Tool] Searching web for: {query}")
    response = tavily.search(
        query=query, 
        max_results=max_results,
        search_depth=depth)

    # clean up - keep what we need
    results = []
    for  r in response['results']:
        results.append({
            "title": r["title"],
            "url": r["url"],
            "content": r["content"]
        })
    print(f" ==> [Tool] Found {len(results)} results")
    return response['results']



if __name__ == "__main__":
    result = web_search("What is AI?")
    print(result)