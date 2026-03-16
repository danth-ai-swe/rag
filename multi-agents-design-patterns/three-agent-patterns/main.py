"""
Three LangGraph Agent Patterns — Demo Runner
=============================================
Runs two end-to-end pipelines that each exercise all three patterns:

  Pattern 1  AnalyzerAgent   — agentic reasoning loop with tools
  Pattern 2  RouterAgent     — LLM-powered conditional routing
  Pattern 3  ReportCompiler  — structured extraction via with_structured_output

Usage:
  python main.py                    # interactive menu
  python main.py --financial ACME   # run financial pipeline directly
  python main.py --support T001     # run support pipeline directly
  python main.py --all              # run all demo scenarios
"""

import asyncio
import sys
from textwrap import indent

from .pipelines.financial import EarningsReport, run_financial_pipeline
from .pipelines.support import SupportTicketAssessment, run_support_pipeline

# ---------------------------------------------------------------------------
# Pretty printers
# ---------------------------------------------------------------------------

def print_header(title: str) -> None:
    bar = "=" * 60
    print(f"\n{bar}")
    print(f"  {title}")
    print(bar)


def print_earnings_report(report: EarningsReport) -> None:
    rev_diff_pct = (
        (report.revenue_actual - report.revenue_consensus) / report.revenue_consensus * 100
        if report.revenue_consensus else 0
    )
    eps_diff_pct = (
        (report.eps_actual - report.eps_consensus) / report.eps_consensus * 100
        if report.eps_consensus else 0
    )

    beat_miss_rev = "BEAT" if rev_diff_pct >= 0 else "MISS"
    beat_miss_eps = "BEAT" if eps_diff_pct >= 0 else "MISS"

    print(f"\n  Company:          {report.company_name} ({report.ticker})")
    print(f"  Quarter:          {report.quarter}")
    print(f"  Revenue:          ${report.revenue_actual:.2f}B  vs  ${report.revenue_consensus:.2f}B  → {beat_miss_rev} {abs(rev_diff_pct):.1f}%")
    print(f"  EPS:              ${report.eps_actual:.2f}       vs  ${report.eps_consensus:.2f}       → {beat_miss_eps} {abs(eps_diff_pct):.1f}%")
    print(f"  Guidance:         {report.guidance_direction.upper()}")
    print(f"  Material risks:   {'YES ⚠' if report.has_material_risks else 'No'}")
    if report.key_risks:
        print(f"  Key risks:        {report.key_risks}")
    print(f"  Processing path:  {report.processing_path}")
    print(f"  Sentiment:        {report.sentiment.upper()}")
    print(f"  Recommendation:   {report.recommendation}")


def print_support_assessment(a: SupportTicketAssessment) -> None:
    print(f"\n  Ticket:           {a.ticket_id}  (Customer: {a.customer_id})")
    print(f"  Tier:             {a.customer_tier.upper()}")
    print(f"  Category:         {a.issue_category}")
    print(f"  Severity:         {a.severity.upper()}")
    print(f"  Production outage:{' YES ⚠' if a.is_production_outage else ' No'}")
    print(f"  Escalation:       {'REQUIRED ⚠' if a.requires_escalation else 'Not required'}")
    print(f"  Handling path:    {a.handling_path}")
    if a.notes:
        print(f"  Notes:            {a.notes}")
    print(f"\n  Draft response:\n{indent(a.draft_response, '    ')}")


# ---------------------------------------------------------------------------
# Demo scenarios
# ---------------------------------------------------------------------------

FINANCIAL_SCENARIOS = [
    ("ACME", "Revenue miss + guidance cut + SEC inquiry → deep dive + risk alert"),
    ("BETA", "Beat + guidance raised → standard summary"),
]

SUPPORT_SCENARIOS = [
    ("T001", "Enterprise customer — production outage → escalate"),
    ("T002", "Standard customer — billing question → standard track"),
    ("T003", "Professional customer — feature request → enterprise track"),
]


async def run_financial_demo(ticker: str) -> None:
    print_header(f"Financial Pipeline — {ticker}")
    print("\nRunning nodes:")
    report = await run_financial_pipeline(ticker)
    print_earnings_report(report)


async def run_support_demo(ticket_id: str) -> None:
    print_header(f"Support Pipeline — {ticket_id}")
    print("\nRunning nodes:")
    assessment = await run_support_pipeline(ticket_id)
    print_support_assessment(assessment)


async def run_all_demos() -> None:
    print("\n" + "=" * 60)
    print("  THREE AGENT PATTERNS — FULL DEMO")
    print("=" * 60)

    print("\n### FINANCIAL PIPELINE DEMOS")
    for ticker, description in FINANCIAL_SCENARIOS:
        print(f"\n  Scenario: {description}")
        await run_financial_demo(ticker)

    print("\n\n### SUPPORT PIPELINE DEMOS")
    for ticket_id, description in SUPPORT_SCENARIOS:
        print(f"\n  Scenario: {description}")
        await run_support_demo(ticket_id)

    print("\n" + "=" * 60)
    print("  All demos complete.")
    print("=" * 60 + "\n")


async def interactive_menu() -> None:
    print("\n" + "=" * 60)
    print("  Three LangGraph Agent Patterns — Demo")
    print("=" * 60)
    print("\nSelect a pipeline to run:\n")
    print("  Financial pipeline:")
    for i, (ticker, desc) in enumerate(FINANCIAL_SCENARIOS, 1):
        print(f"    {i}. {ticker:<6} — {desc}")
    print("\n  Support pipeline:")
    for i, (tid, desc) in enumerate(SUPPORT_SCENARIOS, len(FINANCIAL_SCENARIOS) + 1):
        print(f"    {i}. {tid:<6} — {desc}")
    print(f"\n    {len(FINANCIAL_SCENARIOS) + len(SUPPORT_SCENARIOS) + 1}. Run ALL demos")
    print(f"    0. Exit\n")

    choice = await asyncio.to_thread(input, "Enter choice: ").strip()
    total = len(FINANCIAL_SCENARIOS) + len(SUPPORT_SCENARIOS)

    if choice == "0":
        return
    elif choice == str(total + 1):
        await run_all_demos()
    else:
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(FINANCIAL_SCENARIOS):
                ticker, _ = FINANCIAL_SCENARIOS[idx]
                await run_financial_demo(ticker)
            elif len(FINANCIAL_SCENARIOS) <= idx < total:
                ticket_id, _ = SUPPORT_SCENARIOS[idx - len(FINANCIAL_SCENARIOS)]
                await run_support_demo(ticket_id)
            else:
                print("Invalid choice.")
        except ValueError:
            print("Invalid input.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def main() -> None:
    args = sys.argv[1:]

    if "--all" in args:
        await run_all_demos()
    elif "--financial" in args:
        idx = args.index("--financial")
        ticker = args[idx + 1] if idx + 1 < len(args) else "ACME"
        await run_financial_demo(ticker)
    elif "--support" in args:
        idx = args.index("--support")
        ticket_id = args[idx + 1] if idx + 1 < len(args) else "T001"
        await run_support_demo(ticket_id)
    else:
        await interactive_menu()


if __name__ == "__main__":
    asyncio.run(main())
