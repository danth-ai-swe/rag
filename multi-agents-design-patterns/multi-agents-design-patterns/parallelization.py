import asyncio
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from llm import get_model_llm
load_dotenv()

"""
This example shows the parallelization pattern. We run the Spanish translation agent three
times in parallel, then use a picker agent to select the best result.
"""

llm = get_model_llm()

async def run_translation(msg: str) -> str:
    """Run a single Spanish translation."""
    response = await llm.ainvoke([
        SystemMessage(content="You translate the user's message to Spanish with perfect grammar and natural phrasing."),
        HumanMessage(content=msg),
    ])
    return response.content


async def main():
    msg = input("Hi! Enter a message, and we'll translate it to Spanish.\n\n")

    # Run 3 translations concurrently
    t1, t2, t3 = await asyncio.gather(
        run_translation(msg),
        run_translation(msg),
        run_translation(msg),
    )

    outputs = [t1, t2, t3]
    translations = "\n\n".join(f"Option {i + 1}: {t}" for i, t in enumerate(outputs))
    print(f"\n\nTranslations:\n\n{translations}")

    # Pick the best translation
    best = await llm.ainvoke([
        SystemMessage(content=(
            "You are an expert Spanish translator. Pick the best Spanish translation from the "
            "given options. Evaluate accuracy, grammar, and naturalness. "
            "Respond with ONLY the text of the best translation."
        )),
        HumanMessage(content=f"Input: {msg}\n\nTranslations:\n{translations}"),
    ])

    print("\n\n-----")
    print(f"Best translation: {best.content}")


if __name__ == "__main__":
    asyncio.run(main())
