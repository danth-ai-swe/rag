import asyncio
from typing import Optional, Annotated, TypedDict
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from llm import get_model_llm
load_dotenv()

llm = get_model_llm()


class MarketingCopy(BaseModel):
    headline: str
    body: str
    call_to_action: str


class ValidationResult(BaseModel):
    is_valid: bool
    feedback: str


class TranslatedCopy(BaseModel):
    original_headline: str
    original_body: str
    original_call_to_action: str
    translated_headline: str
    translated_body: str
    translated_call_to_action: str


class ChainState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    product_description: str
    target_language: str
    marketing_copy: Optional[MarketingCopy]
    validation_result: Optional[ValidationResult]
    translated_copy: Optional[TranslatedCopy]


def validate_copy(copy: MarketingCopy) -> ValidationResult:
    """Validate marketing copy against common criteria."""
    feedback_items = []
    is_valid = True

    if len(copy.headline) > 60:
        feedback_items.append("Headline too long (should be under 60 characters)")
        is_valid = False
    if len(copy.body) < 100:
        feedback_items.append("Body too short (should be at least 100 characters)")
        is_valid = False
    if not any(w in copy.call_to_action.lower() for w in ["buy", "learn", "try", "get", "start"]):
        feedback_items.append("CTA should include action words like 'buy', 'learn', 'try', etc.")
        is_valid = False

    return ValidationResult(
        is_valid=is_valid,
        feedback="\n".join(feedback_items) if feedback_items else "All checks passed!",
    )


def marketing_node(state: ChainState) -> dict:
    """Step 1: Generate marketing copy."""
    print("### (Marketing Agent): Generating marketing copy...")
    marketing_llm = llm.with_structured_output(MarketingCopy)
    copy: MarketingCopy = marketing_llm.invoke([
        SystemMessage(content=(
            "Create compelling marketing copy with a headline (under 60 chars), "
            "body (over 100 chars), and a call to action that starts with an action verb "
            "like 'Buy', 'Learn', 'Try', 'Get', or 'Start'."
        )),
        HumanMessage(content=f"Create marketing copy for: {state['product_description']}"),
    ])
    print(f"  Headline: {copy.headline}")
    return {"marketing_copy": copy}


def validation_node(state: ChainState) -> dict:
    """Step 2: Validate the generated copy."""
    print("### (Validation Agent): Validating marketing copy...")
    result = validate_copy(state["marketing_copy"])
    print(f"  Valid: {result.is_valid} | Feedback: {result.feedback}")
    return {"validation_result": result}


def translation_node(state: ChainState) -> dict:
    """Step 3: Translate the validated copy."""
    print("### (Translation Agent): Translating marketing copy...")
    copy = state["marketing_copy"]
    translation_llm = llm.with_structured_output(TranslatedCopy)
    translated: TranslatedCopy = translation_llm.invoke([
        SystemMessage(content=(
            f"Translate the given marketing copy fields to {state['target_language']}. "
            "Return both the originals and the translated versions."
        )),
        HumanMessage(content=(
            f"Translate:\n"
            f"Headline: {copy.headline}\n"
            f"Body: {copy.body}\n"
            f"CTA: {copy.call_to_action}"
        )),
    ])
    return {"translated_copy": translated}


def route_after_validation(state: ChainState) -> str:
    if state.get("validation_result") and state["validation_result"].is_valid:
        return "translation"
    return END


graph_builder = StateGraph(ChainState)
graph_builder.add_node("marketing", marketing_node)
graph_builder.add_node("validation", validation_node)
graph_builder.add_node("translation", translation_node)

graph_builder.add_edge(START, "marketing")
graph_builder.add_edge("marketing", "validation")
graph_builder.add_conditional_edges(
    "validation",
    route_after_validation,
    {"translation": "translation", END: END},
)
graph_builder.add_edge("translation", END)

graph = graph_builder.compile()


async def main() -> None:
    product_description = input("Enter product description: ")
    target_language = input("Enter target language (e.g., 'Spanish'): ")

    result = graph.ainvoke({
        "messages": [],
        "product_description": product_description,
        "target_language": target_language,
        "marketing_copy": None,
        "validation_result": None,
        "translated_copy": None,
    })

    if not result["validation_result"] or not result["validation_result"].is_valid:
        feedback = result["validation_result"].feedback if result["validation_result"] else "Unknown"
        print(f"\nValidation failed:\n{feedback}")
        return

    t = result["translated_copy"]
    print("\nFinal Results:")
    print(f"Original Headline:    {t.original_headline}")
    print(f"Translated Headline:  {t.translated_headline}")
    print(f"\nOriginal Body:        {t.original_body}")
    print(f"Translated Body:      {t.translated_body}")
    print(f"\nOriginal CTA:         {t.original_call_to_action}")
    print(f"Translated CTA:       {t.translated_call_to_action}")


if __name__ == "__main__":
    asyncio.run(main())
