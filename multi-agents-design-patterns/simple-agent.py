import asyncio
import random
import re
from typing import Any

from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import AzureChatOpenAI
from pydantic import BaseModel, SecretStr


class CustomCallbackHandler(BaseCallbackHandler):
    def __init__(self, display_name: str):
        self.event_counter = 0
        self.display_name = display_name

    def on_llm_start(self, serialized: dict, prompts: list, **kwargs: Any) -> None:
        self.event_counter += 1
        print(f"### ({self.display_name}) {self.event_counter}: Agent started")

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        self.event_counter += 1
        text = response.generations[0][0].text[:100] if response.generations else ""
        print(f"### ({self.display_name}) {self.event_counter}: Agent ended with output {text}")

    def on_tool_start(self, serialized: dict, input_str: str, **kwargs: Any) -> None:
        self.event_counter += 1
        name = serialized.get("name", "unknown")
        print(f"### ({self.display_name}) {self.event_counter}: Agent started tool {name}")

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        self.event_counter += 1
        print(f"### ({self.display_name}) {self.event_counter}: Agent ended tool with result {output}")


@tool
def random_number(_max: int) -> int:
    """Generate a random number up to the provided maximum."""
    return random.randint(0, _max)


@tool
def multiply_by_two(x: int) -> int:
    """Simple multiplication by two."""
    return x * 2


class FinalResult(BaseModel):
    number: int


async def main() -> None:
    user_input = await asyncio.to_thread(input, "Enter a max number: ")

    start_hooks = CustomCallbackHandler(display_name="Start Agent")
    multiply_hooks = CustomCallbackHandler(display_name="Multiply Agent")

    start_llm = AzureChatOpenAI(
        azure_deployment="gpt-4o-mini",
        api_version="2025-01-01-preview",
        azure_endpoint="https://apim-maya-gpt-fnt-dev.azure-api.net/",
        temperature=0,
        top_p=1,
        max_tokens=3500,
        timeout=60,
        api_key=SecretStr("f1b45e89bb97442fa34258c2310fac10"),
        verbosity="medium",
        max_retries=3, callbacks=[start_hooks])
    multiply_llm = AzureChatOpenAI(
        azure_deployment="gpt-4o-mini",
        api_version="2025-01-01-preview",
        azure_endpoint="https://apim-maya-gpt-fnt-dev.azure-api.net/",
        temperature=0,
        top_p=1,
        max_tokens=3500,
        timeout=60,
        api_key=SecretStr("f1b45e89bb97442fa34258c2310fac10"),
        verbosity="medium",
        max_retries=3, callbacks=[multiply_hooks])

    start_agent = create_agent(start_llm, tools=[random_number])
    messages1: Any = {
        "messages": [
            SystemMessage(content=(
                "Generate a random number using the random_number tool. "
                "If the number is even, respond with 'EVEN: <number>'. "
                "If the number is odd, respond with 'ODD: <number>'."
            )),
            HumanMessage(content=f"Generate a random number between 0 and {user_input}."),
        ]
    }
    result = start_agent.invoke(messages1)

    last_content = result["messages"][-1].content
    print(f"\nStart Agent final output: {last_content}")

    if "ODD" in last_content.upper():
        nums = re.findall(r"\d+", last_content)
        num_str = nums[-1] if nums else user_input
        print(f"### (Start Agent): Handing off to Multiply Agent (odd number: {num_str})")

        multiply_agent = create_agent(multiply_llm, tools=[multiply_by_two])
        messages: Any = {
            "messages": [
                SystemMessage(content=(
                    "Multiply the given number by 2 using the multiply_by_two tool "
                    "and return the final result as 'RESULT: <number>'."
                )),
                HumanMessage(content=f"Multiply {num_str} by 2."),
            ]
        }
        multiply_result = multiply_agent.invoke(messages)
        print(f"Multiply Agent final output: {multiply_result['messages'][-1].content}")

    print("Done!")


if __name__ == "__main__":
    asyncio.run(main())
