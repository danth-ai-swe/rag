from typing import List

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool


class AnalyzerAgent:
    """
    Generic analysis agent.

    Args:
        llm:   Any LangChain chat model (must support tool-calling).
        tools: List of LangChain tools the model may call while reasoning.
        prompt: System prompt that defines the domain, process, and output format.
    """

    def __init__(self, llm: BaseChatModel, tools: List[BaseTool], prompt: str):
        self._llm = llm
        self._tools = tools
        self._prompt = prompt
        self._tool_map = {t.name: t for t in tools}

    async def analyze(self, context: str) -> str:
        """
        Run the analysis loop.

        1. Send system prompt + user context to the LLM.
        2. If the LLM calls tools, execute them and feed results back.
        3. Repeat until no more tool calls — return the final text response.

        Args:
            context: The data or question to analyse (user-level input).
        Returns:
            Free-text analysis summary produced by the LLM.
        """
        llm_with_tools = self._llm.bind_tools(self._tools) if self._tools else self._llm

        messages: list = [
            {"role": "system", "content": self._prompt},
            {"role": "user", "content": context},
        ]

        while True:
            response: AIMessage = await llm_with_tools.ainvoke(messages)
            messages.append(response)

            # No tool calls → the LLM is done reasoning
            if not getattr(response, "tool_calls", None):
                return response.content

            # Execute every tool call and append results
            for tc in response.tool_calls:
                tool = self._tool_map.get(tc["name"])
                if tool is None:
                    result = f"[Error] Unknown tool: {tc['name']}"
                else:
                    result = await tool.ainvoke(tc["args"])

                messages.append(
                    ToolMessage(
                        content=str(result),
                        tool_call_id=tc["id"],
                    )
                )
