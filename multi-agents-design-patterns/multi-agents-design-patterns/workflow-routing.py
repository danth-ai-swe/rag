import asyncio
import uuid
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, BaseMessage
from dotenv import load_dotenv
from llm import get_model_llm
load_dotenv()

"""
This example shows the handoffs/routing pattern. A triage step detects the language of the
request and routes it to the appropriate language agent. Responses are streamed to the user.
"""


detect_llm = get_model_llm()

AGENTS = {
    "french": (
        detect_llm,
        "You only speak French.",
    ),
    "spanish": (
        detect_llm,
        "You only speak Spanish.",
    ),
    "english": (
        detect_llm,
        "You only speak English.",
    ),
}


def detect_language(message: str) -> str:
    """Classify the language of a message into french, spanish, or english."""
    response = detect_llm.invoke([
        SystemMessage(content=(
            "Detect the language of the user's message. "
            "Reply with exactly one word: 'french', 'spanish', or 'english'."
        )),
        HumanMessage(content=message),
    ])
    lang = response.content.strip().lower()
    return lang if lang in AGENTS else "english"


async def main():
    conversation_id = str(uuid.uuid4().hex[:16])
    print(f"[Conversation ID: {conversation_id}]")

    msg = input("Hi! We speak French, Spanish and English. How can I help? ")

    history: list[BaseMessage] = []
    current_language = detect_language(msg)

    while True:
        history.append(HumanMessage(content=msg))
        llm, system_prompt = AGENTS[current_language]

        print(f"\n[Routing to {current_language}_agent]")
        print("Assistant: ", end="", flush=True)

        # Stream the response token by token
        response_content = ""
        async for chunk in llm.astream(
            [SystemMessage(content=system_prompt)] + history
        ):
            if chunk.content:
                print(chunk.content, end="", flush=True)
                response_content += chunk.content

        print("\n")
        history.append(AIMessage(content=response_content))

        user_msg = input("Enter a message: ")
        current_language = detect_language(user_msg)
        msg = user_msg


if __name__ == "__main__":
    asyncio.run(main())
