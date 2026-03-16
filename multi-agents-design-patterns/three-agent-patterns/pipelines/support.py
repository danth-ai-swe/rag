import asyncio
from typing import Annotated, Any, Literal, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from ..agents import (
    AnalyzerAgent,
    ReportCompiler,
    RouterAgent,
    RoutingTool,
    build_extraction_prompt,
)
from ..llm_provider import get_chat_model

# ---------------------------------------------------------------------------
# Mock tools
# ---------------------------------------------------------------------------

MOCK_CUSTOMER_HISTORY: dict[str, str] = {
    "C001": """
Customer: Acme Enterprise Ltd  |  Tier: Enterprise  |  Tenure: 4 years
Recent tickets (last 90 days):
  - 2024-10-01  BILLING   Resolved in 2h — invoice discrepancy ($12 000)
  - 2024-09-15  TECHNICAL Resolved in 4h — API rate-limit misconfiguration
  - 2024-08-20  TECHNICAL Open 48h before resolution — data export failure
Annual contract value: $240 000  |  Renewal date: 2025-03-01
""",
    "C002": """
Customer: Bob Smith  |  Tier: Standard  |  Tenure: 6 months
Recent tickets (last 90 days):
  - 2024-10-10  BILLING  Resolved in 24h — payment method update
Annual contract value: $1 200  |  Renewal date: 2025-04-15
""",
    "C003": """
Customer: TechCorp GmbH  |  Tier: Professional  |  Tenure: 2 years
Recent tickets (last 90 days): None
Annual contract value: $36 000  |  Renewal date: 2025-06-01
""",
}

MOCK_SLA: dict[str, str] = {
    "C001": "Enterprise SLA: P1 response ≤ 1h, P2 ≤ 4h, dedicated CSM assigned.",
    "C002": "Standard SLA: P1 response ≤ 24h, P2 ≤ 72h, shared support queue.",
    "C003": "Professional SLA: P1 response ≤ 4h, P2 ≤ 24h, CSM on-call.",
}

MOCK_TICKETS: dict[str, dict] = {
    "T001": {
        "customer_id": "C001",
        "subject": "Production database completely inaccessible — all users locked out",
        "body": (
            "Our entire engineering team cannot access the production database. "
            "All API calls are returning 503. This is causing complete service outage "
            "for our 50 000 end users. We need immediate resolution."
        ),
        "category_hint": "technical",
    },
    "T002": {
        "customer_id": "C002",
        "subject": "How do I change my credit card?",
        "body": "Hi, I'd like to update the credit card on my account. Thanks.",
        "category_hint": "billing",
    },
    "T003": {
        "customer_id": "C003",
        "subject": "Feature request: CSV bulk export",
        "body": (
            "It would be great if we could export all records as a CSV file in bulk. "
            "Currently we have to export page by page which is very time-consuming."
        ),
        "category_hint": "feature_request",
    },
}


@tool
async def get_customer_history(customer_id: str) -> str:
    """
    Retrieve the support and account history for a customer.

    Args:
        customer_id: The unique customer identifier (e.g. 'C001').
    """
    return MOCK_CUSTOMER_HISTORY.get(
        customer_id, f"No history found for customer '{customer_id}'."
    )


@tool
async def check_sla(customer_id: str) -> str:
    """
    Look up the SLA tier and response time commitments for a customer.

    Args:
        customer_id: The unique customer identifier (e.g. 'C001').
    """
    return MOCK_SLA.get(
        customer_id, f"No SLA record found for customer '{customer_id}'."
    )


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

TICKET_TRIAGE_PROMPT = """\
You are a support ticket analysis agent. Examine the incoming ticket and
the customer's account history to produce a structured triage assessment.

PROCESS
1. Use get_customer_history to pull the customer's past interactions and account details.
2. Use check_sla to determine the customer's service tier and response commitments.
3. Analyse the ticket content for severity indicators.

OUTPUT — a summary covering:
- Issue category (billing / technical / account_access / feature_request)
- Severity (critical / high / medium / low) with justification
- Relevant customer context (tier, tenure, contract value, recent issues)
- Whether the issue is likely a production outage
- Recommended handling path
"""

TICKET_ROUTER_PROMPT = """\
You are a routing agent for a customer support pipeline.
Read the upstream triage analysis and call select_route with the
correct handling path.

ROUTES
- route="escalate"           → Critical severity OR enterprise customer with P1 issue
- route="enterprise_track"   → Enterprise / Professional customer with non-critical issue
- route="standard_track"     → Standard-tier customer or feature request / billing query

INSTRUCTIONS
1. Read the upstream triage analysis carefully.
2. Apply the criteria above in order (escalate takes priority).
3. Call select_route EXACTLY ONCE.

EXAMPLES
  Enterprise customer, production outage, all users locked out
  → select_route(route="escalate")

  Professional customer, CSV export feature request
  → select_route(route="enterprise_track")

  Standard customer asking how to update credit card
  → select_route(route="standard_track")
"""

ESCALATION_PROMPT = """\
You are a senior support engineer handling an escalated critical ticket.
Based on the upstream triage in the conversation history, provide:
1. Immediate mitigation steps the on-call engineer should take right now.
2. Root-cause hypotheses to investigate in parallel.
3. Customer communication template (acknowledge + ETA).
4. Post-incident actions to prevent recurrence.
Keep your response concise and action-oriented.
"""

ENTERPRISE_RESPONSE_PROMPT = """\
You are an enterprise customer success manager drafting a response to a
professional or enterprise-tier customer. Based on the triage analysis,
write a personalised, high-quality response that:
- Acknowledges the issue with appropriate empathy.
- Sets clear expectations for resolution timeline per their SLA.
- Offers a concrete next step or workaround if available.
"""

STANDARD_RESPONSE_PROMPT = """\
You are a friendly support agent drafting a response to a standard-tier
customer. Based on the triage analysis, write a clear, helpful reply that:
- Addresses the customer's question or issue directly.
- Provides step-by-step instructions where relevant.
- Is warm but concise.
"""

# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

class SupportTicketAssessment(BaseModel):
    """Structured output for customer support ticket triage."""

    ticket_id: str = Field(description="Unique ticket identifier")
    customer_id: str = Field(description="Customer identifier")
    customer_tier: Literal["enterprise", "professional", "standard"] = Field(
        description="Customer service tier"
    )
    issue_category: Literal["billing", "technical", "account_access", "feature_request"] = Field(
        description="Category of the support issue"
    )
    severity: Literal["critical", "high", "medium", "low"] = Field(
        description="Severity level of the issue"
    )
    is_production_outage: bool = Field(
        description="True if the issue is causing a live production outage"
    )
    handling_path: str = Field(
        description="Which handling path was selected: escalate, enterprise_track, or standard_track"
    )
    requires_escalation: bool = Field(
        description="True if the ticket needs immediate escalation to senior staff"
    )
    draft_response: str = Field(
        description="Draft response message to send to the customer"
    )
    notes: Optional[str] = Field(
        default=None,
        description="Additional context or follow-up actions for the support team",
    )


# ---------------------------------------------------------------------------
# LangGraph state
# ---------------------------------------------------------------------------

class SupportState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    ticket_id: str
    customer_id: str
    ticket_subject: str
    ticket_body: str
    selected_route: Optional[str]
    assessment: Optional[dict]


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------

async def analyze_ticket_node(state: SupportState) -> dict[str, Any]:
    """Step 1 — Triage the ticket using customer history and SLA data."""
    llm = get_chat_model()
    analyzer = AnalyzerAgent(
        llm=llm,
        tools=[get_customer_history, check_sla],
        prompt=TICKET_TRIAGE_PROMPT,
    )
    context = (
        f"Ticket ID: {state['ticket_id']}\n"
        f"Customer ID: {state['customer_id']}\n"
        f"Subject: {state['ticket_subject']}\n"
        f"Body: {state['ticket_body']}"
    )
    analysis = await analyzer.analyze(context)
    print(f"  [Analyzer] Triage complete ({len(analysis)} chars)")
    return {"messages": [AIMessage(content=analysis, name="ticket_analyzer")]}


async def route_ticket_node(state: SupportState) -> dict[str, Any]:
    """Step 2 — Route the ticket based on triage analysis."""
    llm = get_chat_model()
    routing_tool = RoutingTool()
    router = RouterAgent(llm=llm, routing_tool=routing_tool, prompt=TICKET_ROUTER_PROMPT)
    context = "\n\n".join(
        m.content for m in state["messages"] if hasattr(m, "content") and m.content
    )
    route = await router.decide(context)
    print(f"  [Router] Selected route: {route}")
    return {"selected_route": route}


async def escalation_node(state: SupportState) -> dict[str, Any]:
    """Step 3a — Critical issue: escalation guidance + comms template."""
    llm = get_chat_model()
    analyzer = AnalyzerAgent(llm=llm, tools=[], prompt=ESCALATION_PROMPT)
    context = "\n\n".join(
        m.content for m in state["messages"] if hasattr(m, "content") and m.content
    )
    result = await analyzer.analyze(context)
    print(f"  [Escalation] Response ready ({len(result)} chars)")
    return {"messages": [AIMessage(content=result, name="escalation_handler")]}


async def enterprise_response_node(state: SupportState) -> dict[str, Any]:
    """Step 3b — Enterprise/professional track: high-touch response."""
    llm = get_chat_model()
    analyzer = AnalyzerAgent(llm=llm, tools=[], prompt=ENTERPRISE_RESPONSE_PROMPT)
    context = "\n\n".join(
        m.content for m in state["messages"] if hasattr(m, "content") and m.content
    )
    result = await analyzer.analyze(context)
    print(f"  [EnterpriseResponse] Response ready ({len(result)} chars)")
    return {"messages": [AIMessage(content=result, name="enterprise_csm")]}


async def standard_response_node(state: SupportState) -> dict[str, Any]:
    """Step 3c — Standard track: friendly self-service response."""
    llm = get_chat_model()
    analyzer = AnalyzerAgent(llm=llm, tools=[], prompt=STANDARD_RESPONSE_PROMPT)
    context = "\n\n".join(
        m.content for m in state["messages"] if hasattr(m, "content") and m.content
    )
    result = await analyzer.analyze(context)
    print(f"  [StandardResponse] Response ready ({len(result)} chars)")
    return {"messages": [AIMessage(content=result, name="support_agent")]}


async def compile_assessment_node(state: SupportState) -> dict[str, Any]:
    """Step 4 — Extract a validated SupportTicketAssessment."""
    llm = get_chat_model()
    prompt = build_extraction_prompt(SupportTicketAssessment)
    compiler = ReportCompiler(llm=llm, schema=SupportTicketAssessment, prompt=prompt)
    assessment: SupportTicketAssessment = await compiler.compile(state["messages"])
    assessment_dict = assessment.model_dump()
    assessment_dict["handling_path"] = state.get("selected_route", "unknown")
    assessment_dict["ticket_id"] = state["ticket_id"]
    assessment_dict["customer_id"] = state["customer_id"]
    print(f"  [Compiler] Assessment compiled: {assessment.severity} / {assessment.issue_category}")
    return {"assessment": assessment_dict}


# ---------------------------------------------------------------------------
# Routing function
# ---------------------------------------------------------------------------

def route_decision(state: SupportState) -> str:
    route = state.get("selected_route", "")
    return {
        "escalate":         "escalation",
        "enterprise_track": "enterprise_response",
        "standard_track":   "standard_response",
    }.get(route, "standard_response")


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def _build_graph() -> Any:
    builder = StateGraph(SupportState)

    builder.add_node("analyze_ticket",      analyze_ticket_node)
    builder.add_node("route_ticket",        route_ticket_node)
    builder.add_node("escalation",          escalation_node)
    builder.add_node("enterprise_response", enterprise_response_node)
    builder.add_node("standard_response",   standard_response_node)
    builder.add_node("compile_assessment",  compile_assessment_node)

    builder.add_edge(START, "analyze_ticket")
    builder.add_edge("analyze_ticket", "route_ticket")
    builder.add_conditional_edges(
        "route_ticket",
        route_decision,
        {
            "escalation":          "escalation",
            "enterprise_response": "enterprise_response",
            "standard_response":   "standard_response",
        },
    )
    builder.add_edge("escalation",          "compile_assessment")
    builder.add_edge("enterprise_response", "compile_assessment")
    builder.add_edge("standard_response",   "compile_assessment")
    builder.add_edge("compile_assessment",  END)

    return builder.compile()


_graph = None


def _get_graph():
    global _graph
    if _graph is None:
        _graph = _build_graph()
    return _graph


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

async def run_support_pipeline(ticket_id: str) -> SupportTicketAssessment:
    """
    Run the customer support triage pipeline for a ticket.

    Args:
        ticket_id: Ticket identifier — one of 'T001', 'T002', 'T003' in the demo.
    Returns:
        A validated SupportTicketAssessment instance.
    """
    ticket = MOCK_TICKETS.get(ticket_id)
    if not ticket:
        raise ValueError(f"Unknown ticket ID: {ticket_id}. Available: {list(MOCK_TICKETS)}")

    graph = _get_graph()
    result = await asyncio.to_thread(
        graph.ainvoke,
        {
            "messages": [HumanMessage(content=f"Triage support ticket {ticket_id}")],
            "ticket_id": ticket_id,
            "customer_id": ticket["customer_id"],
            "ticket_subject": ticket["subject"],
            "ticket_body": ticket["body"],
            "selected_route": None,
            "assessment": None,
        },
    )
    return SupportTicketAssessment(**result["assessment"])
