from typing import Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool


class RoutingTool:
    """
    Holds the LLM's routing decision as mutable state.

    The `select_route` attribute is a proper LangChain `@tool` that closes
    over this instance, so calling it updates `self._route`.
    """

    def __init__(self):
        self._route: Optional[str] = None

        # Build the tool as a closure so it can write back to self._route.
        @tool
        async def select_route(
                route: Optional[str] = None,
                error_details: Optional[str] = None,
        ) -> str:
            """
            Select which path the workflow should take.

            Call this tool EXACTLY ONCE after reading the upstream context.

            Args:
                route:         The chosen route name (e.g. 'earnings_deep_dive').
                               Pass None only when you also provide error_details.
                error_details: If a route cannot be determined, explain why.
            """
            if error_details:
                self._route = None
                return f"Routing failed: {error_details}"
            self._route = route
            return f"Route selected: {route}"

        self.select_route = select_route

    @property
    def route(self) -> Optional[str]:
        """The route selected by the LLM after `RouterAgent.decide()` runs."""
        return self._route

    def reset(self) -> None:
        """Reset the stored route so the same RoutingTool can be reused."""
        self._route = None


class RouterAgent:
    """
    Reads previous context and calls `RoutingTool.select_route` to record a
    routing decision. Each `RouterAgent` is configured for a specific workflow
    by providing a prompt that lists available routes and their criteria.

    Args:
        llm:          Any LangChain chat model that supports tool-calling.
        routing_tool: A fresh `RoutingTool` instance (one per pipeline run).
        prompt:       System prompt listing available routes and routing logic.
    """

    def __init__(
            self,
            llm: BaseChatModel,
            routing_tool: RoutingTool,
            prompt: str,
    ):
        self._llm = llm
        self._routing_tool = routing_tool
        self._prompt = prompt

    @property
    def route(self) -> Optional[str]:
        """Shortcut to the routing tool's stored decision."""
        return self._routing_tool.route

    async def decide(self, context: str) -> Optional[str]:
        """
        Ask the LLM to classify `context` into one of the available routes.

        The LLM is forced to call `select_route` exactly once; the tool call
        updates `RoutingTool._route`. The selected route is then returned.

        Args:
            context: Upstream analysis text or conversation summary.
        Returns:
            The selected route string, or None if routing failed.
        """
        llm_with_tool = self._llm.bind_tools(
            [self._routing_tool.select_route],
            tool_choice="select_route",  # force the model to call the tool
        )

        messages: list = [
            {"role": "system", "content": self._prompt},
            {"role": "user", "content": context},
        ]

        response: AIMessage = await llm_with_tool.ainvoke(messages)

        # Execute the tool call so the route is stored in RoutingTool
        if getattr(response, "tool_calls", None):
            await self._routing_tool.select_route.ainvoke(response.tool_calls[0]["args"])

        return self._routing_tool.route
