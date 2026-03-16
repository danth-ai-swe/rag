# Multi-Agents Design Patterns — Codebase Overview

## Table of Contents

1. [Project Purpose](#1-project-purpose)
2. [Technology Stack](#2-technology-stack)
3. [Project Structure](#3-project-structure)
4. [Core Concepts](#4-core-concepts)
5. [Design Patterns](#5-design-patterns)
   - [Prompt Chaining](#51-prompt-chaining)
   - [Workflow Routing](#52-workflow-routing)
   - [Parallelization](#53-parallelization)
   - [Orchestrator-Workers](#54-orchestrator-workers)
   - [Evaluator-Optimizer](#55-evaluator-optimizer)
6. [Basic Examples](#6-basic-examples)
7. [Evaluation Framework](#7-evaluation-framework)
8. [Shared Architecture Concepts](#8-shared-architecture-concepts)
9. [Data Flow Diagrams](#9-data-flow-diagrams)
10. [Running the Code](#10-running-the-code)
11. [Dependencies](#11-dependencies)

---

## 1. Project Purpose

This project is an **educational reference implementation** of five foundational multi-agent design patterns using OpenAI's agent framework. It demonstrates how to structure, orchestrate, and evaluate AI agents for complex, real-world tasks.

The codebase also includes a **translation evaluation system** that benchmarks agent quality against labeled datasets, using both Langfuse (cloud) and HuggingFace (local) backends.

---

## 2. Technology Stack

| Layer | Technology |
|---|---|
| Agent Framework | `openai-agents` (OpenAI) |
| Data Validation | Pydantic v2 |
| Async Runtime | Python `asyncio` |
| Observability | Langfuse, OpenTelemetry |
| NLP Evaluation | NLTK (BLEU score) |
| Datasets | HuggingFace `datasets` |
| Configuration | `python-dotenv` |

---

## 3. Project Structure

```
multi-agents-design-patterns/
│
├── simple-agent.py                        # Intro: basic agent + handoff + hooks
├── simple-react-agent.py                  # Intro: ReAct pattern (Reason + Act)
│
├── multi-agents-design-patterns/          # Five canonical design patterns
│   ├── prompt-chaining.py                 # Sequential pipeline
│   ├── workflow-routing.py                # Input classification + routing
│   ├── parallelization.py                 # Concurrent execution + voting
│   ├── orchestrator-workers.py            # Central coordinator + workers
│   └── evaluator-optimizer.py             # Iterative feedback loop
│
├── eval-agents/                           # Agent evaluation and benchmarking
│   ├── translation-agent-eval.py          # Evaluation via Langfuse datasets
│   ├── translation-agent-local-eval.py    # Evaluation via HuggingFace datasets
│   └── build-langfuse-dataset.py          # Tool to create Langfuse datasets
│
├── requirements.txt
└── README.MD
```

---

## 4. Core Concepts

### Agents

An **Agent** is an AI-powered unit with a defined role, instructions, and a set of tools and/or handoffs. It receives input, reasons, optionally calls tools, and produces output (structured or unstructured).

```python
agent = Agent(
    name="My Agent",
    instructions="You do X.",
    tools=[some_tool],
    handoffs=[other_agent],
    output_type=MyPydanticModel,   # optional structured output
)
```

### Tools

Tools are Python functions decorated with `@function_tool`. The agent decides when to call them. Their type hints define the contract.

```python
@function_tool
def translate_text(text: str, target_language: str) -> str:
    ...
```

### Handoffs

An agent can transfer control to another agent using `handoffs`. The receiving agent continues the conversation with the same context.

```python
triage_agent = Agent(handoffs=[french_agent, spanish_agent, english_agent])
```

### Hooks

`AgentHooks` provide a lifecycle callback interface for observability and debugging:

```python
class CustomAgentHooks(AgentHooks):
    async def on_start(self, context, agent): ...
    async def on_end(self, context, agent, output): ...
    async def on_handoff(self, context, agent, source): ...
    async def on_tool_start(self, context, agent, tool): ...
    async def on_tool_end(self, context, agent, tool, result): ...
```

### Structured Output (Pydantic)

Agents can return structured data defined with Pydantic models, enabling type-safe downstream processing:

```python
class MarketingCopy(BaseModel):
    headline: str
    body: str
    call_to_action: str
```

### Tracing

Wrap operations in `trace()` to group them for observability:

```python
with trace("Translate and evaluate", group_id=conversation_id):
    result = await Runner.run(agent, input)
```

---

## 5. Design Patterns

### 5.1 Prompt Chaining

**File:** `multi-agents-design-patterns/prompt-chaining.py`

**Concept:** Break a complex task into a **sequential pipeline** of agents, where each agent's output becomes the next agent's input.

**Implementation:** A 3-stage marketing content pipeline:

```
Product Description
    │
    ▼
[Marketing Agent]  →  MarketingCopy (headline, body, CTA)
    │
    ▼
[Validation Agent] →  ValidationResult (is_valid, feedback)
    │ (if valid)
    ▼
[Translation Agent] → TranslatedCopy (original + translated fields)
```

**Key Pydantic Models:**

| Model | Fields |
|---|---|
| `MarketingCopy` | `headline`, `body`, `call_to_action` |
| `ValidationResult` | `is_valid`, `feedback` |
| `TranslatedCopy` | all fields from `MarketingCopy` + translated versions |

**Validation Rules (enforced by tool):**
- Headline must be under 60 characters
- Body must be over 100 characters
- CTA must contain an action word

**When to use:** Any multi-step workflow where each stage produces structured data consumed by the next stage — content pipelines, document processing, data transformation workflows.

---

### 5.2 Workflow Routing

**File:** `multi-agents-design-patterns/workflow-routing.py`

**Concept:** A **triage agent** classifies incoming requests and routes them to the appropriate specialized agent.

**Implementation:** Language-based routing for a multilingual assistant:

```
User Input
    │
    ▼
[Triage Agent]
    ├── French?   → [French Agent]
    ├── Spanish?  → [Spanish Agent]
    └── English?  → [English Agent]
```

**Key features:**
- Uses `Runner.run_streamed()` for real-time streaming output
- Processes `RawResponsesStreamEvent` for token-by-token display
- Supports **multi-turn conversations** with a shared conversation history

**When to use:** Systems that receive heterogeneous input types — multi-language support, intent-based routing (support vs. sales vs. technical), content classification.

---

### 5.3 Parallelization

**File:** `multi-agents-design-patterns/parallelization.py`

**Concept:** Run the **same agent multiple times concurrently** to produce independent candidate outputs, then use a voting agent to select the best result.

**Implementation:** Spanish translation with 3-way consensus:

```
Input Text
    │
    ├──────────────────────────────────────┐
    │                    │                 │
    ▼                    ▼                 ▼
[Spanish Agent 1]  [Spanish Agent 2]  [Spanish Agent 3]
    │                    │                 │
    └──────────┬──────────┘─────────────────┘
               ▼
     [Translation Picker Agent]
               │
               ▼
        Best Translation
```

**Concurrency mechanism:**

```python
translations = await asyncio.gather(
    Runner.run(spanish_agent, input),
    Runner.run(spanish_agent, input),
    Runner.run(spanish_agent, input),
)
```

**When to use:** Tasks where quality matters and variance exists — translation, code generation, creative writing, any output where consensus improves reliability.

---

### 5.4 Orchestrator-Workers

**File:** `multi-agents-design-patterns/orchestrator-workers.py`

**Concept:** A **central orchestrator** analyzes a project, decomposes it into typed tasks with dependencies, dispatches each task to a specialized worker, adjusts remaining tasks based on results, and synthesizes a final report.

**Architecture:**

```
Project Requirements
    │
    ▼
[Orchestrator: analyze_project_requirements()]
    │  → Produces: List[Task] with execution order
    │
    ▼
For each Task (respecting dependencies):
    ├── BACKEND    → [Backend Worker]
    ├── FRONTEND   → [Frontend Worker]
    ├── ANALYSIS   → [Analysis Worker]
    └── INTEGRATION→ [Integration Worker]
    │
    ▼
[Orchestrator: adjust_tasks()]  ← dynamically modifies remaining tasks
    │
    ▼
[Orchestrator: synthesize_results()]
    │
    ▼
OrchestratorResult (all completed + summary)
```

**Task Model:**

```python
class Task(BaseModel):
    task_id: str
    description: str
    type: TaskType          # BACKEND | FRONTEND | ANALYSIS | INTEGRATION
    dependencies: List[str] # IDs of tasks that must complete first
    status: str
    context: str
    file_paths: List[str]
```

**Key capabilities:**
- Dependency graph management (tasks only run after their dependencies complete)
- Dynamic task adjustment — the orchestrator can modify remaining tasks based on earlier results
- Per-task-type worker specialization

**When to use:** Large autonomous workflows — software development, research pipelines, multi-step data engineering, any project that can be decomposed into heterogeneous subtasks.

---

### 5.5 Evaluator-Optimizer

**File:** `multi-agents-design-patterns/evaluator-optimizer.py`

**Concept:** A **generator** creates output, an **evaluator** scores it with feedback, and the loop repeats until quality is satisfactory.

**Implementation:** Iterative story outline generation:

```
User Topic
    │
    ▼
[Story Outline Generator] ──────────────────┐
    │                                        │
    ▼                                        │ (re-generate with feedback)
[Evaluator]                                  │
    ├── "pass"           → Done ✓            │
    └── "needs_improvement" → feedback ──────┘
```

**Evaluation model:**

```python
class EvaluationFeedback(BaseModel):
    feedback: str
    score: Literal["pass", "needs_improvement", "fail"]
```

**Important design note:** The evaluator is instructed to **never pass on the first attempt**, ensuring at least one iteration of refinement always occurs.

**When to use:** Any quality-sensitive generation task — writing, code review, report generation, any workflow where iterative improvement is more reliable than single-shot generation.

---

## 6. Basic Examples

### `simple-agent.py` — Handoff + Hooks

Demonstrates the fundamental building blocks:

- **Agents:** `Start Agent` → generates random number; `Multiply Agent` → multiplies by 2
- **Handoff condition:** if the number is odd, hand off to Multiply Agent
- **Hooks:** `CustomAgentHooks` tracks every lifecycle event with a counter

### `simple-react-agent.py` — ReAct Pattern

Extends the basics with explicit **Reason → Act** cycles:

- **Agents:** `Find Even Agent` → keeps trying until it finds an even number; `Multiply Agent`
- **Tools:** `random_number()`, `is_even()`, `multiply_by_two()`
- **Pattern:** Agent reasons about tool output before deciding next action

---

## 7. Evaluation Framework

The `eval-agents/` directory implements a full agent evaluation pipeline for translation quality.

### Core Evaluation Logic (shared by both eval scripts)

**Step 1 — Generate translations (parallelization pattern):**

```python
translations = await asyncio.gather(
    Runner.run(spanish_agent, input),
    Runner.run(spanish_agent, input),
    Runner.run(spanish_agent, input),
)
```

**Step 2 — Vote for best translation:**

```python
best = await Runner.run(translation_picker, candidates)
```

**Step 3 — Score against expected:**

```python
bleu = calculate_bleu_score(predicted, expected)
exact = (predicted.strip().lower() == expected.strip().lower())
```

**BLEU Score:** Uses NLTK `sentence_bleu()` with smoothing, scaled to 0–100.

---

### `translation-agent-eval.py` — Langfuse Backend

- Loads evaluation datasets from **Langfuse** (cloud dataset management)
- Logs results back to Langfuse for tracking
- Supports both **interactive** (single item) and **batch** (full dataset) modes

### `translation-agent-local-eval.py` — HuggingFace Backend

- Loads up to 50 examples from the `opus_books` English→Spanish dataset on **HuggingFace**
- No external services required — fully local
- Same evaluation logic as the Langfuse version

### `build-langfuse-dataset.py` — Dataset Builder

- Pulls English-Spanish pairs from HuggingFace `opus_books`
- Creates a named dataset in Langfuse (`en-es-translation-benchmark`)
- Uploads 50 input/expected-output pairs for use in evaluations

> **Security note:** This file hardcodes API credentials. In production, use environment variables via `python-dotenv`.

---

## 8. Shared Architecture Concepts

### Async-First Design

Every agent run is an `async` operation. Concurrent tasks use `asyncio.gather()`:

```python
results = await asyncio.gather(*[Runner.run(agent, inp) for inp in inputs])
```

### Pydantic for Contracts

Structured agent outputs use Pydantic models. This enforces type safety across agent boundaries and makes downstream processing reliable.

### `Runner.run()` vs `Runner.run_streamed()`

| Method | Use Case |
|---|---|
| `Runner.run(agent, input)` | Wait for complete output |
| `Runner.run_streamed(agent, input)` | Stream tokens in real time |

### Single Trace Across Parallel Operations

When running multiple agents in parallel, all runs are wrapped in a single `trace()` context so they appear grouped in observability tools.

---

## 9. Data Flow Diagrams

### Prompt Chaining
```
[Input] → Agent A → structured output A → Agent B → structured output B → Agent C → [Final Output]
```

### Routing
```
[Input] → Triage Agent → classifies → routes to → Specialist Agent → [Output]
```

### Parallelization
```
[Input] → Agent (×N concurrent) → N candidates → Voting Agent → [Best Output]
```

### Orchestrator-Workers
```
[Requirements] → Orchestrator (plan) → Workers (execute) → Orchestrator (adjust+synthesize) → [Report]
```

### Evaluator-Optimizer
```
[Input] → Generator → output → Evaluator → pass? → [Output]
                  ↑                      ↓ no
                  └─── feedback ─────────┘
```

---

## 10. Running the Code

```bash
# Install dependencies
pip install -r requirements.txt

# Basic examples
python simple-agent.py
python simple-react-agent.py

# Design patterns
python multi-agents-design-patterns/prompt-chaining.py
python multi-agents-design-patterns/workflow-routing.py
python multi-agents-design-patterns/parallelization.py
python multi-agents-design-patterns/orchestrator-workers.py
python multi-agents-design-patterns/evaluator-optimizer.py

# Evaluation
python eval-agents/translation-agent-local-eval.py    # no external services needed
python eval-agents/build-langfuse-dataset.py          # create Langfuse dataset
python eval-agents/translation-agent-eval.py          # evaluate against Langfuse dataset
```

Set required environment variables in a `.env` file:

```
OPENAI_API_KEY=...
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_HOST=...
```

---

## 11. Dependencies

```
openai-agents       # Core agent framework
pydantic>=2.0.0     # Structured data models
python-dotenv       # Environment variable management
langfuse            # Cloud observability + datasets
opentelemetry-sdk   # Telemetry collection
datasets            # HuggingFace dataset loading
nltk>=3.8.1         # BLEU score calculation
nest_asyncio        # Async event loop compatibility
```

---

## Summary

This codebase covers the five canonical multi-agent design patterns with clean, runnable Python implementations:

| Pattern | Core Idea | Typical Use Case |
|---|---|---|
| **Prompt Chaining** | Sequential staged processing | Content pipelines, document workflows |
| **Routing** | Classify then delegate | Multi-language, intent routing |
| **Parallelization** | Run N times, vote for best | Translation, code gen, creative tasks |
| **Orchestrator-Workers** | Plan → delegate → synthesize | Autonomous project execution |
| **Evaluator-Optimizer** | Generate → critique → refine | Quality-sensitive generation |

Together, these patterns form a practical toolkit for building robust, observable, and composable multi-agent AI systems.
