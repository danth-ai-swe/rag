import sys
import os

# Make multi-agents-design-patterns/ importable so we can reach llm2.py
sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "multi-agents-design-patterns"),
)

from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from pydantic import SecretStr


def get_chat_model():
    """Return the singleton AzureChatOpenAI model (gpt-4o-mini)."""
    return AzureChatOpenAI(
        azure_deployment="gpt-4o-mini",
        api_version="2025-01-01-preview",
        azure_endpoint="https://apim-maya-gpt-fnt-dev.azure-api.net/",
        temperature=0,
        top_p=1,
        max_tokens=3500,
        timeout=60,
        api_key=SecretStr("f1b45e89bb97442fa34258c2310fac10"),
        verbosity="medium",
        max_retries=3
    )


def get_embedding_model():
    """Return the singleton AzureOpenAIEmbeddings model (text-embedding-3-small)."""
    return AzureOpenAIEmbeddings(
        azure_deployment="text-embedding-3-small",
        api_version="2025-01-01-preview",
        azure_endpoint="https://apim-maya-gpt-fnt-dev.azure-api.net/",
        api_key=SecretStr(" "),
        timeout=60,
        max_retries=3,
    )
