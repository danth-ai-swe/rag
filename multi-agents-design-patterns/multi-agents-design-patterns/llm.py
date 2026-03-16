from functools import lru_cache

from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from pydantic import SecretStr
from tenacity import retry, stop_after_attempt, wait_exponential

set_llm_cache(InMemoryCache())


@lru_cache(maxsize=1)
def get_model_llm():
    llm = AzureChatOpenAI(
        azure_deployment="gpt-4o-mini",
        api_version="2025-01-01-preview",
        azure_endpoint="https://apim-maya-gpt-fnt-dev.azure-api.net/",
        temperature=0,
        top_p=1,
        max_tokens=3500,
        timeout=60,
        api_key=SecretStr("f1b45e89bb97442fa34258c2310fac1"),
        verbosity="medium",
        max_retries=3
    )
    return llm


@lru_cache(maxsize=1)
def get_model_embedding():
    embedding = AzureOpenAIEmbeddings(
        azure_deployment="text-embedding-3-small",
        api_version="2025-01-01-preview",
        azure_endpoint="https://apim-maya-gpt-fnt-dev.azure-api.net/",
        api_key=SecretStr("f1b45e89bb97442fa34258c2310fac1"),
        timeout=60,
        max_retries=3,
    )
    return embedding


def retry_async():
    return retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True
    )


@retry_async()
async def aembed_documents(texts: list[str]) -> list[list[float]]:
    embedding_model = get_model_embedding()
    return await embedding_model.aembed_documents(texts)


@retry_async()
async def aembed_query(text: str) -> list[float]:
    embedding_model = get_model_embedding()
    return await embedding_model.aembed_query(text)


@retry_async()
async def ainvoke_llm(prompt: str) -> str:
    llm = get_model_llm()
    response = await llm.ainvoke(prompt)
    return response.content
