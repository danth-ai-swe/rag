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
    build_extraction_prompt
)
from ..llm_provider import get_chat_model

# ---------------------------------------------------------------------------
# Mock tools (replace with real APIs in production)
# ---------------------------------------------------------------------------

MOCK_FILINGS: dict[str, str] = {
    "ACME": """
10-Q Filing — ACME Corp (Q3 2024)
Revenue:      $2.41B  (consensus: $2.60B — miss of 7.3%)
EPS:          $0.78   (consensus: $0.85 — miss of 8.2%)
Gross Margin: 38.2%   (prior year: 41.5%)
Operating CF: $310M   (prior year: $480M)
Guidance:     Full-year revenue guidance cut from $10.5B to $9.8B.
Risk Factors: Ongoing SEC inquiry into revenue recognition practices.
              Auditor issued going-concern note on covenant compliance.
""",
    "BETA": """
10-Q Filing — Beta Inc (Q3 2024)
Revenue:      $1.82B  (consensus: $1.80B — beat of 1.1%)
EPS:          $1.12   (consensus: $1.10 — beat of 1.8%)
Gross Margin: 52.1%   (prior year: 51.0%)
Operating CF: $620M   (prior year: $540M)
Guidance:     Full-year guidance raised from $7.2B to $7.5B.
Risk Factors: Normal competitive and macroeconomic risks.
""",
}

MOCK_TRANSCRIPTS: dict[str, str] = {
    "ACME": """
Earnings Call Transcript — ACME Corp Q3 2024
CEO: "We faced unexpected headwinds in our enterprise segment. Customer
      decision cycles elongated significantly in the quarter."
CFO: "We are lowering full-year guidance to reflect ongoing softness.
      We expect Q4 revenue between $2.3B and $2.4B."
Analyst: "Can you comment on the SEC inquiry?"
CFO: "We are fully cooperating. We believe we have properly accounted for
      all revenue. However, until the inquiry concludes, there is uncertainty."
""",
    "BETA": """
Earnings Call Transcript — Beta Inc Q3 2024
CEO: "We delivered another strong quarter, driven by our cloud segment.
      Enterprise adoption continues to accelerate."
CFO: "We are raising full-year guidance. Our pipeline remains robust
      and we expect continued momentum in Q4."
Analyst: "Any changes to capital allocation plans?"
CFO: "We are expanding our share buyback programme by $500M."
""",
}


@tool
async def fetch_filing(ticker: str) -> str:
    """
    Fetch the latest 10-Q SEC filing for a company.

    Args:
        ticker: Stock ticker symbol (e.g. 'ACME').
    """
    return MOCK_FILINGS.get(
        ticker.upper(),
        f"No filing data available for ticker '{ticker}'.",
    )


@tool
async def get_transcript(ticker: str) -> str:
    """
    Fetch the latest earnings call transcript for a company.

    Args:
        ticker: Stock ticker symbol (e.g. 'ACME').
    """
    return MOCK_TRANSCRIPTS.get(
        ticker.upper(),
        f"No transcript data available for ticker '{ticker}'.",
    )


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

EARNINGS_ANALYSIS_PROMPT = """\
You are a financial analysis agent specialising in public company earnings.
Examine quarterly filings and earnings call transcripts to produce an
investment-relevant summary.

PROCESS
1. Use fetch_filing to retrieve the latest 10-Q data for the given ticker.
2. Use get_transcript to pull the most recent earnings call.
3. Cross-reference reported figures against consensus estimates.

OUTPUT — a clear summary covering:
- Revenue and EPS vs. consensus (beat / miss and % difference)
- Management guidance change (raised / maintained / lowered / withdrawn)
- Key risk factors mentioned in the filing or call
- Notable segment or margin shifts
"""

DOCUMENT_ROUTER_PROMPT = """\
You are a routing agent for a financial document processing pipeline.
Read the upstream earnings analysis and call select_route with the
correct processing path.

ROUTES
- route="earnings_deep_dive"  → Revenue miss > 5 %  OR  guidance lowered
- route="standard_summary"    → Results in line with expectations (within ±3 %)
- route="risk_alert"          → Material risk factors flagged (SEC inquiry,
                                 going-concern note, covenant breach, restatement)

INSTRUCTIONS
1. Read the upstream analysis carefully.
2. Apply the route criteria above.
3. Call select_route EXACTLY ONCE.

EXAMPLES
  Revenue missed consensus by 12 %, guidance cut
  → select_route(route="earnings_deep_dive")

  EPS beat by $0.02, guidance maintained
  → select_route(route="standard_summary")

  SEC investigation and auditor going-concern note detected
  → select_route(route="risk_alert")
"""

DEEP_ANALYSIS_PROMPT = """\
You are a senior equity analyst performing a detailed review of a company
that missed estimates or flagged material risks. Based on the upstream
analysis already in the conversation, provide an extended assessment covering:
- Root causes of the miss or risk
- Probability and timeline of resolution
- Impact on valuation multiples
- Comparable situations at peer companies
- Recommended investor action (hold / reduce / avoid)
"""

STANDARD_SUMMARY_PROMPT = """\
You are a financial journalist writing a brief earnings recap.
Based on the upstream analysis in the conversation, write a concise
2-3 paragraph summary suitable for an investor newsletter:
- What the company reported vs. expectations
- Management tone and guidance change
- One-line investment takeaway
"""


# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

class EarningsReport(BaseModel):
    """Structured output for quarterly earnings analysis."""

    company_name: str = Field(description="Company legal name")
    ticker: str = Field(description="Stock ticker symbol (upper-case)")
    quarter: str = Field(description="Fiscal quarter and year, e.g. 'Q3 2024'")
    revenue_actual: float = Field(description="Reported revenue in billions USD")
    revenue_consensus: float = Field(description="Analyst consensus revenue estimate in billions USD")
    eps_actual: float = Field(description="Reported earnings per share")
    eps_consensus: float = Field(description="Analyst consensus EPS estimate")
    guidance_direction: Literal["raised", "maintained", "lowered", "withdrawn"] = Field(
        description="Direction of forward guidance change"
    )
    has_material_risks: bool = Field(
        description="True if material risk factors were flagged (SEC, going-concern, etc.)"
    )
    key_risks: Optional[str] = Field(
        default=None,
        description="Brief summary of material risks; null if none were found",
    )
    processing_path: str = Field(
        description="Which analysis path was taken: earnings_deep_dive, standard_summary, or risk_alert"
    )
    sentiment: Literal["bullish", "neutral", "bearish"] = Field(
        description="Overall investment sentiment based on the full analysis"
    )
    recommendation: str = Field(
        description="One-sentence analyst recommendation for investors"
    )


# ---------------------------------------------------------------------------
# LangGraph state
# ---------------------------------------------------------------------------

class FinancialState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    ticker: str
    selected_route: Optional[str]
    report: Optional[dict]


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------

async def analyze_earnings_node(state: FinancialState) -> dict[str, Any]:
    """Step 1 — Fetch filings and produce an earnings analysis."""
    llm = get_chat_model()
    analyzer = AnalyzerAgent(
        llm=llm,
        tools=[fetch_filing, get_transcript],
        prompt=EARNINGS_ANALYSIS_PROMPT,
    )
    analysis = await analyzer.analyze(
        f"Analyse the latest quarterly earnings for ticker: {state['ticker']}"
    )
    print(f"  [Analyzer] Analysis complete ({len(analysis)} chars)")
    return {"messages": [AIMessage(content=analysis, name="earnings_analyzer")]}


async def route_document_node(state: FinancialState) -> dict[str, Any]:
    """Step 2 — Route the workflow based on analysis results."""
    llm = get_chat_model()
    routing_tool = RoutingTool()
    router = RouterAgent(llm=llm, routing_tool=routing_tool, prompt=DOCUMENT_ROUTER_PROMPT)

    # Pass the full accumulated analysis as context
    context = "\n\n".join(
        m.content for m in state["messages"] if hasattr(m, "content") and m.content
    )
    route = await router.decide(context)
    print(f"  [Router] Selected route: {route}")
    return {"selected_route": route}


async def deep_analysis_node(state: FinancialState) -> dict[str, Any]:
    """Step 3a — In-depth review for misses and risk flags."""
    llm = get_chat_model()
    analyzer = AnalyzerAgent(llm=llm, tools=[], prompt=DEEP_ANALYSIS_PROMPT)
    context = "\n\n".join(
        m.content for m in state["messages"] if hasattr(m, "content") and m.content
    )
    result = await analyzer.analyze(context)
    print(f"  [DeepAnalysis] Complete ({len(result)} chars)")
    return {"messages": [AIMessage(content=result, name="deep_analyst")]}


async def standard_summary_node(state: FinancialState) -> dict[str, Any]:
    """Step 3b — Quick newsletter-style summary for in-line results."""
    llm = get_chat_model()
    analyzer = AnalyzerAgent(llm=llm, tools=[], prompt=STANDARD_SUMMARY_PROMPT)
    context = "\n\n".join(
        m.content for m in state["messages"] if hasattr(m, "content") and m.content
    )
    result = await analyzer.analyze(context)
    print(f"  [StandardSummary] Complete ({len(result)} chars)")
    return {"messages": [AIMessage(content=result, name="summary_writer")]}


async def compile_report_node(state: FinancialState) -> dict[str, Any]:
    """Step 4 — Extract a validated EarningsReport from the conversation."""
    llm = get_chat_model()
    prompt = build_extraction_prompt(EarningsReport)
    compiler = ReportCompiler(llm=llm, schema=EarningsReport, prompt=prompt)
    report: EarningsReport = await compiler.compile(state["messages"])
    # Override processing_path from the actual router decision
    report_dict = report.model_dump()
    report_dict["processing_path"] = state.get("selected_route", "unknown")
    print(f"  [Compiler] Report compiled: {report.company_name} — {report.sentiment}")
    return {"report": report_dict}


# ---------------------------------------------------------------------------
# Routing function (LangGraph conditional edge)
# ---------------------------------------------------------------------------

def route_decision(state: FinancialState) -> str:
    route = state.get("selected_route", "")
    return {
        "earnings_deep_dive": "deep_analysis",
        "standard_summary": "standard_summary",
        "risk_alert": "deep_analysis",  # risk alerts also get deep analysis
    }.get(route, "standard_summary")


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def _build_graph() -> Any:
    builder = StateGraph(FinancialState)

    builder.add_node("analyze_earnings", analyze_earnings_node)
    builder.add_node("route_document", route_document_node)
    builder.add_node("deep_analysis", deep_analysis_node)
    builder.add_node("standard_summary", standard_summary_node)
    builder.add_node("compile_report", compile_report_node)

    builder.add_edge(START, "analyze_earnings")
    builder.add_edge("analyze_earnings", "route_document")
    builder.add_conditional_edges(
        "route_document",
        route_decision,
        {
            "deep_analysis": "deep_analysis",
            "standard_summary": "standard_summary",
        },
    )
    builder.add_edge("deep_analysis", "compile_report")
    builder.add_edge("standard_summary", "compile_report")
    builder.add_edge("compile_report", END)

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

async def run_financial_pipeline(ticker: str) -> EarningsReport:
    """
    Run the complete financial earnings analysis pipeline.

    Args:
        ticker: Stock ticker symbol to analyse (e.g. 'ACME' or 'BETA').
    Returns:
        A validated EarningsReport instance.
    """
    graph = _get_graph()
    result = await asyncio.to_thread(
        graph.invoke,
        {
            "messages": [HumanMessage(content=f"Analyse quarterly earnings for {ticker.upper()}")],
            "ticker": ticker.upper(),
            "selected_route": None,
            "report": None,
        },
    )
    return EarningsReport(**result["report"])
