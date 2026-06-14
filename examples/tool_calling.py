"""
Raw Tool Calling Example
========================
Demonstrates tool calling using `chat_completion` directly — no automatic loop.
The model returns tool calls, you execute them manually, feed results back,
and call the model again to get the final answer.

Use this when you need full control over the tool execution flow.
For the automatic loop, see tool_calling_with_loop.py.

Usage:
    uv run python examples/tool_calling.py
"""

import json
from fusion_ai_sdk.llm_sdk import LLMInvoker
from dotenv import load_dotenv

load_dotenv()


# --- Tool definition ---

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City name, e.g. 'Paris'",
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit. Defaults to celsius.",
                    },
                },
                "required": ["location"],
            },
        },
    }
]


# --- Actual Python function ---

def get_weather(location: str, unit: str = "celsius") -> dict:
    """Simulated weather API. Replace with a real implementation."""
    return {"location": location, "temperature": 22, "unit": unit, "condition": "Sunny"}


def main():
    invoker = LLMInvoker()

    messages = [
        {"role": "user", "content": "What's the weather like in Paris?"}
    ]

    llm_input = LLMInvoker.ChatCompletionInput(
        provider="ollama",          # Works with "gemini" or "ollama" (tool-capable models)
        model_name="ministral-3:8b-cloud",
        messages=messages,
        tools=tools,
        tool_choice="auto",
    )

    print(f"Calling {llm_input.provider} / {llm_input.model_name}...")

    # --- First call: model may return tool calls ---
    response = invoker.chat_completion(llm_input)

    if not response.success:
        print(f"Error: {response.error_message}")
        return

    if response.tool_calls:
        print(f"\nModel requested {len(response.tool_calls)} tool call(s):")

        # Append the assistant's tool call message to the conversation
        messages.append({
            "role": "assistant",
            "content": response.response or "",
            "tool_calls": response.tool_calls,
        })

        # Execute each tool and append results
        for tc in response.tool_calls:
            fn_name = tc["function"]["name"]
            fn_args = tc["function"]["arguments"]  # Already a dict — no json.loads() needed
            print(f"  → Calling {fn_name}({fn_args})")

            result = get_weather(**fn_args)

            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(result),
            })

        # --- Second call: model generates the final answer ---
        final_input = LLMInvoker.ChatCompletionInput(
            provider=llm_input.provider,
            model_name=llm_input.model_name,
            messages=messages,
        )
        final_response = invoker.chat_completion(final_input)

        print(f"\nFinal response: {final_response.response}")
        print(f"Total latency: {response.timing.latency_ms + final_response.timing.latency_ms:.0f}ms")
    else:
        # Model answered directly without calling any tools
        print(f"\nResponse: {response.response}")


if __name__ == "__main__":
    main()
