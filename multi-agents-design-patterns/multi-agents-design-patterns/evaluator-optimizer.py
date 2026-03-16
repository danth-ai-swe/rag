from __future__ import annotations

import asyncio
from typing import Literal, TypedDict, Annotated, Optional
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, BaseMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from dotenv import load_dotenv

load_dotenv()

"""
This example shows the evaluator-optimizer (LLM-as-a-judge) pattern.
The generator produces a story outline; the evaluator scores it and provides feedback.
The loop continues until the evaluator is satisfied.
"""

llm = ChatOpenAI(model="gpt-4o-mini")


class EvaluationFeedback(BaseModel):
    feedback: str
    score: Literal["pass", "needs_improvement", "fail"]


class EvalState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    latest_outline: Optional[str]
    evaluation_score: Optional[str]
    iteration: int


def generator_node(state: EvalState) -> dict:
    """Generate or refine a story outline based on the conversation so far."""
    response = llm.invoke([
        SystemMessage(content=(
            "You generate a very short story outline based on the user's input. "
            "If there is any feedback provided, use it to improve the outline."
        )),
        *state["messages"],
    ])
    print("Story outline generated")
    return {
        "messages": [response],
        "latest_outline": response.content,
        "iteration": state.get("iteration", 0) + 1,
    }


def evaluator_node(state: EvalState) -> dict:
    """Evaluate the latest story outline and return structured feedback."""
    evaluator_llm = llm.with_structured_output(EvaluationFeedback)
    result: EvaluationFeedback = evaluator_llm.invoke([
        SystemMessage(content=(
            "You evaluate a story outline and decide if it's good enough. "
            "If it's not good enough, provide specific feedback on what needs to be improved. "
            "Never give it a pass on the first try."
        )),
        HumanMessage(content=f"Please evaluate this story outline:\n\n{state['latest_outline']}"),
    ])

    print(f"Evaluator score: {result.score}")

    # Append feedback as a user message so the generator sees it as instruction
    feedback_msg = HumanMessage(content=f"Feedback: {result.feedback}")
    return {
        "messages": [feedback_msg],
        "evaluation_score": result.score,
    }


def should_continue(state: EvalState) -> str:
    """Continue looping until the evaluator gives a 'pass'."""
    if state.get("evaluation_score") == "pass":
        print("Story outline is good enough, exiting.")
        return END
    print("Re-running with feedback")
    return "generator"


graph_builder = StateGraph(EvalState)
graph_builder.add_node("generator", generator_node)
graph_builder.add_node("evaluator", evaluator_node)

graph_builder.add_edge(START, "generator")
graph_builder.add_edge("generator", "evaluator")
graph_builder.add_conditional_edges(
    "evaluator",
    should_continue,
    {"generator": "generator", END: END},
)

graph = graph_builder.compile()


async def main() -> None:
    msg = input("What kind of story would you like to hear? ")

    result = await graph.ainvoke(
        {
            "messages": [HumanMessage(content=msg)],
            "latest_outline": None,
            "evaluation_score": None,
            "iteration": 0,
        },
        {"recursion_limit": 50},
    )

    print(f"\nFinal story outline:\n{result['latest_outline']}")


if __name__ == "__main__":
    asyncio.run(main())
