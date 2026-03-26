"""
This is a simple AI agent that can answer questions using web search and calculations.
"""

from openai import OpenAI
from dotenv import load_dotenv
import json
import inspect
from datetime import datetime
import os

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LOCAL_OLLAMA_URL"),
    api_key="ollama",
)



# dummy tools

def web_search(query):
    """Perform web search using Google Search API"""
    print(f"  [Tool Called] web_search('{query}')")
    return f"Found 3 articles about: {query}. Key facts: AI agents use LLMs as their brain, can run autonomously, and use tools like web search."


def calculate(expression: str) -> str:
    """A real calculator tool."""
    print(f"  [Tool Called] calculate('{expression}')")
    try:
        return str(eval(expression))  # safe for simple math
    except Exception as e:
        return f"Error: {e}"

def get_current_date():
    """Get the current date."""
    print(f"  [Tool Called] get_current_date()")
    return datetime.now().strftime("%Y-%m-%d")
    

# Map tool names to actual functions
TOOLS = {
    "web_search": web_search,
    "calculate": calculate,
    "get_current_date": get_current_date,
}

# ==================== TOOL SCHEMA ========================
# This tells the LLM what tools exist and how to call them.

TOOL_SCHEMA = [
{
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for information on any topic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Perform a mathematical calculation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression, e.g. '15 * 24'"}
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_date",
            "description": "Get the current date.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    }
]


# ==================== Ai Agent Loop ========================
def run_agent(user_question):
    print(f"\n{'='*50}")
    print(f"User: {user_question}")
    print(f"{'='*50}")

    messages = [
        {
            "role": "system",
            "content": "You are a research assistant. Use tools to find information, then give a clear, structured answer."
        },
        {"role": "user", "content": user_question}
    ]

    # THE LOOP — keeps going until the LLM stops calling tools
    step = 1
    max_steps = 5    # prevent infinite loop
    while True:
        print(f"\n  [Step {step}] LLM is thinking...")
        
        response = client.chat.completions.create(
            model="llama3.2:3b",
            messages=messages,
            tools=TOOL_SCHEMA,
            # tool_choice="required" # "required"  # LLM decides: use a tool OR answer
        )

        message = response.choices[0].message

        # did the LLM wants to call a tool
        if message.tool_calls:
            # Add the LLM's decision to history
            print(f"  [Tool Call] {message.tool_calls[0].function.name}")
            messages.append(message)

            # Execute EACH tool the LLM requested
            for tool_call in message.tool_calls:
                tool_name = tool_call.function.name
                raw_args = tool_call.function.arguments
                try:
                    tool_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    # Model returned truncated JSON — try closing open braces this mostly happens with Openrouter free API
                    fixed = raw_args.strip()
                    fixed += "}" * (fixed.count("{") - fixed.count("}"))
                    try:
                        tool_args = json.loads(fixed)
                        print(f"  [WARN] Fixed truncated JSON: {tool_args}")
                    except json.JSONDecodeError as e:
                        print(f"  [ERROR] Could not parse tool arguments: {e}")
                        print(f"  [DEBUG] Raw arguments: {repr(raw_args)}")
                        raise

                # Fallback: if model didn't provide required args, skip and notify LLM
                required = {
                    "web_search": "query",
                    "calculate": "expression",
                }
                required_arg = required.get(tool_name)
                if required_arg and not tool_args.get(required_arg):
                    print(f"  [WARN] Model called {tool_name} with no args — skipping")
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": f"Error: missing required argument '{required_arg}'. Please retry and provide it."
                    })
                    step += 1
                    continue

                # Strip any args the function doesn't accept (model hallucinations)
                fn = TOOLS[tool_name]
                valid_params = inspect.signature(fn).parameters
                tool_args = {k: v for k, v in tool_args.items() if k in valid_params}

                print(f"  [LLM] chose tool: {tool_name} with args: {tool_args}")
                result = fn(**tool_args)  # actually run the tool

                # Add tool result back to the conversation
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result
                })
                step += 1
                if step > max_steps:
                    print(f"\n  [WARN] Max steps ({max_steps}) reached. Stopping.")
                    break
        else:
             # No tool call = LLM is ready to give the final answer
            print(f"\n  [Done] LLM has enough info. Writing final answer...")
            print(f"\n{'-'*50}")
            print(message.content)
            return message.content


# ── RUN IT ──────────────────────────────────────────────────
if __name__ == "__main__":
    # run_agent("What are AI agents and how many days are in 3 weeks?")
    run_agent("What is the current date? and what is AI agent ?")