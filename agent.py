import os
import json
from dotenv import load_dotenv
from groq import Groq
from tools import detect_objects, extract_web_data

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


def select_tool(user_request):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "detect_objects",
                "description": "Detect objects in an uploaded image",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "image_path": {"type": "string"}
                    },
                    "required": ["image_path"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "extract_web_data",
                "description": "Extract structured data from a website",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string"}
                    },
                    "required": ["url"]
                }
            }
        }
    ]

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "Select the appropriate tool for the user's request."
            },
            {
                "role": "user",
                "content": user_request
            }
        ],
        tools=tools,
        tool_choice="auto"
    )

    message = response.choices[0].message

    if message.tool_calls:
        tool = message.tool_calls[0]

        return {
            "tool": tool.function.name,
            "arguments": json.loads(tool.function.arguments)
        }

    return {
        "tool": None,
        "response": message.content
    }


def execute_agent(user_request):

    selected = select_tool(user_request)

    available_tools = {
        "detect_objects": detect_objects,
        "extract_web_data": extract_web_data
    }

    tool_name = selected.get("tool")

    if tool_name not in available_tools:
        return selected

    try:
        result = available_tools[tool_name](
            **selected["arguments"]
        )

        return {
            "selected_tool": tool_name,
            "result": result
        }

    except Exception as error:
        return {
            "status": "error",
            "message": str(error)
        }


if __name__ == "__main__":
    request = input("Enter your request: ")
    result = execute_agent(request)
    print(json.dumps(result, indent=4))