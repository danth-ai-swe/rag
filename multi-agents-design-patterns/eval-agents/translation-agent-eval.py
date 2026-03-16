import asyncio
import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langfuse import Langfuse
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

"""
Translation evaluation using Langfuse datasets.
Runs 3 parallel translations, picks the best, then scores against expected output.
"""


def load_env():
    """Load environment variables from .env file and forward Langfuse credentials."""
    load_dotenv()
    for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST"):
        value = os.getenv(key)
        if value:
            os.environ[key] = value


translation_llm = ChatOpenAI(model="gpt-4o-mini")
picker_llm = ChatOpenAI(model="gpt-4o-mini")


async def _single_translation(msg: str) -> str:
    response = await translation_llm.ainvoke([
        SystemMessage(content="You translate the user's message to Spanish with perfect grammar and natural phrasing."),
        HumanMessage(content=msg),
    ])
    return response.content


async def run_translation(msg: str) -> dict:
    """Run 3 parallel translations and pick the best."""
    t1, t2, t3 = await asyncio.gather(
        _single_translation(msg),
        _single_translation(msg),
        _single_translation(msg),
    )
    outputs = [t1, t2, t3]
    translations = "\n\n".join(f"Option {i + 1}: {t}" for i, t in enumerate(outputs))

    best = await picker_llm.ainvoke([
        SystemMessage(content=(
            "You are an expert Spanish translator. Pick the best Spanish translation from the "
            "given options. Evaluate accuracy, grammar, and naturalness. "
            "Respond with ONLY the text of the best translation."
        )),
        HumanMessage(content=f"Input: {msg}\n\nTranslations:\n{translations}"),
    ])

    return {
        "input": msg,
        "translations": outputs,
        "best": best.content,
    }


def calculate_bleu_score(reference: str, candidate: str) -> float:
    """
    Calculate BLEU score on a 0-100 scale.

    Args:
        reference: Expected/reference translation.
        candidate: Candidate translation to evaluate.
    Returns:
        BLEU score between 0 and 100.
    """
    ref_tokens = reference.lower().split()
    cand_tokens = candidate.lower().split()
    smoothing = SmoothingFunction().method1
    try:
        score = sentence_bleu(
            [ref_tokens], cand_tokens,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smoothing,
        )
    except Exception as e:
        print(f"Error calculating BLEU score: {e}")
        score = sentence_bleu(
            [ref_tokens], cand_tokens,
            weights=(1, 0, 0, 0),
            smoothing_function=smoothing,
        )
    return score * 100


async def evaluate_on_dataset(dataset_name: str, num_examples: int) -> list:
    """Evaluate the agent on examples from a Langfuse dataset."""
    langfuse = Langfuse()
    print(f"Evaluating on dataset '{dataset_name}'...")

    try:
        dataset = langfuse.get_dataset(dataset_name)
        print(f"Found dataset with {len(dataset.items)} items")
    except Exception as e:
        print(f"Error retrieving dataset: {e}")
        return []

    results = []
    items_to_process = min(num_examples, len(dataset.items))
    print(f"Processing {items_to_process} examples...")

    for i in range(items_to_process):
        item = dataset.items[i]
        print(f"\n===== Processing example {i + 1}/{items_to_process} =====")
        try:
            english_text = (
                item.input.get("text", f"Default example {i + 1}")
                if hasattr(item, "input")
                else f"Default example {i + 1}"
            )
            print(f"English text: {english_text}")
            result = await run_translation(english_text)
            print(f"\nBest translation: {result['best']}")

            expected = (
                item.expected_output.get("text")
                if hasattr(item, "expected_output")
                else None
            )

            if expected:
                print(f"Expected translation: {expected}")
                bleu = calculate_bleu_score(expected, result["best"])
                exact = result["best"].strip().lower() == expected.strip().lower()
                print(f"BLEU score: {bleu:.2f}/100 | Exact match: {exact}")
                result.update({"expected": expected, "bleu_score": bleu, "exact_match": exact})
            else:
                print("No expected translation found for comparison")
                result.update({"expected": None, "bleu_score": None, "exact_match": None})

            results.append(result)
        except Exception as e:
            print(f"Error processing item {i + 1}: {e}")
            continue

    # Overall metrics
    valid = [r for r in results if r["exact_match"] is not None]
    if valid:
        exact_matches = sum(1 for r in valid if r["exact_match"])
        bleu_scores = [r["bleu_score"] for r in valid if r["bleu_score"] is not None]
        avg_bleu = sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0
        print(f"\nOverall performance:")
        print(f"Exact matches: {exact_matches}/{len(valid)} ({exact_matches / len(valid):.2%})")
        print(f"Average BLEU score: {avg_bleu:.2f}/100")

    return results


async def main():
    load_env()

    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        print("Downloading NLTK punkt tokenizer...")
        nltk.download("punkt")

    dataset_name = "en-es-translation-benchmark"

    print("1. Interactive mode")
    print("2. Dataset evaluation mode")
    choice = input("Enter choice (1/2): ")

    if choice == "2":
        num_examples = int(input("How many examples to evaluate? (1-20): "))
        num_examples = min(20, max(1, num_examples))
        results = await evaluate_on_dataset(dataset_name, num_examples)

        print("\n===== EVALUATION SUMMARY =====")
        for i, result in enumerate(results):
            print(f"Example {i + 1}:")
            print(f"  Input: {result['input']}")
            print(f"  Best translation: {result['best']}")
            if result["expected"]:
                print(f"  Expected: {result['expected']}")
                print(f"  Exact match: {result['exact_match']}")
                print(f"  BLEU score: {result['bleu_score']:.2f}/100")
            print("-" * 40)
    else:
        msg = input("Enter a message to translate to Spanish: ")
        result = await run_translation(msg)

        print("\nTranslation candidates:")
        for i, t in enumerate(result["translations"]):
            print(f"  {i + 1}: {t}")
        print(f"\nBest translation: {result['best']}")


if __name__ == "__main__":
    asyncio.run(main())
