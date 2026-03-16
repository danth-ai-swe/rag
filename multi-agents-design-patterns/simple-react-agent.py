import asyncio
import random
import re
from typing import Any

from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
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
def random_number(max: int) -> int:
    """Generate a random number up to the provided maximum."""
    return random.randint(0, max)


@tool
def multiply_by_two(x: int) -> int:
    """Simple multiplication by two."""
    return x * 2


@tool
def is_even(x: int) -> bool:
    """Check if a number is even."""
    return x % 2 == 0


class FinalResult(BaseModel):
    original_number: int
    multiplied_number: int


async def main() -> None:
    user_input = await asyncio.to_thread(input, "Enter a max number: ")

    find_even_hooks = CustomCallbackHandler(display_name="Find Even Agent")
    multiply_hooks = CustomCallbackHandler(display_name="Multiply Agent")

    find_even_llm = AzureChatOpenAI(
        azure_deployment="gpt-4o-mini",
        api_version="2025-01-01-preview",
        azure_endpoint="https://apim-maya-gpt-fnt-dev.azure-api.net/",
        temperature=0,
        top_p=1,
        max_tokens=3500,
        timeout=60,
        api_key=SecretStr("f1b45e89bb97442fa34258c2310fac10"),
        verbosity="medium",
        max_retries=3, callbacks=[find_even_hooks])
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

    find_even_agent = AzureChatOpenAI(
        azure_deployment="gpt-4o-mini",
        api_version="2025-01-01-preview",
        azure_endpoint="https://apim-maya-gpt-fnt-dev.azure-api.net/",
        temperature=0,
        top_p=1,
        max_tokens=3500,
        timeout=60,
        api_key=SecretStr("f1b45e89bb97442fa34258c2310fac10"),
        verbosity="medium",
        max_retries=3)
    find_even_agent = create_agent(find_even_llm, tools=[random_number, is_even])
    multiply_agent = create_agent(multiply_llm, tools=[multiply_by_two])

    try:
        messages2: Any = {
            "messages": [
                SystemMessage(content=(
                    "Your task is to find an even number. "
                    "1. Generate a random number using the random_number tool. "
                    "2. Check if it is even using the is_even tool. "
                    "3. If odd, repeat until you find an even number. "
                    "4. Once found, respond with 'EVEN FOUND: <number>'."
                )),
                HumanMessage(content=f"Find an even number between 0 and {user_input}."),
            ]
        }
        find_result = find_even_agent.invoke(messages2, config=RunnableConfig(recursion_limit=40))

        last_content = find_result["messages"][-1].content
        print(f"\nFind Even Agent result: {last_content}")

        nums = re.findall(r"\d+", last_content)
        even_num = nums[-1] if nums else "2"
        print(f"### (Find Even Agent): Handing off to Multiply Agent (even number: {even_num})")
        messages: Any = {
            "messages": [
                SystemMessage(content=(
                    "You receive an even number. Multiply it by 2 using the multiply_by_two tool "
                    "and return both the original and the result."
                )),
                HumanMessage(content=f"Multiply {even_num} by 2."),
            ]
        }
        multiply_result = multiply_agent.invoke(messages)

        final = multiply_result["messages"][-1].content
        print(f"Multiply Agent final output: {final}")

    except Exception as e:
        print(f"Error occurred: {str(e)}")
        print("Try running again with a different input number.")
    finally:
        print("Done!")


if __name__ == "__main__":
    asyncio.run(main())
