from __future__ import annotations

import asyncio
from enum import Enum
from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
from llm import get_model_llm


"""
This example shows the orchestrator-workers pattern. A central Orchestrator decomposes a
project description into typed tasks with dependencies, dispatches each task to a specialized
LLM-backed worker, and synthesizes a final report.
"""


class TaskType(str, Enum):
    BACKEND = "backend"
    FRONTEND = "frontend"
    ANALYSIS = "analysis"
    INTEGRATION = "integration"


class Task(BaseModel):
    """Represents a single work unit."""
    task_id: str
    description: str
    type: TaskType
    dependencies: List[str] = Field(default_factory=list)
    status: str = "pending"
    context: Dict[str, Any] = Field(default_factory=dict)
    file_paths: List[str] = Field(default_factory=list)


class TaskResult(BaseModel):
    """Result of a task execution."""
    task_id: str
    success: bool
    output: str
    error: Optional[str] = None


class ProjectAnalysis(BaseModel):
    """Ordered breakdown of a project into tasks."""
    tasks: List[Task]
    execution_order: List[str]


class OrchestratorResult(BaseModel):
    """Final result of the orchestration process."""
    all_tasks_completed: bool
    results: List[TaskResult]
    summary: str


WORKER_SYSTEM_PROMPTS: Dict[TaskType, str] = {
    TaskType.BACKEND: (
        "You are a backend developer. Execute the described backend task "
        "and write a concise summary of what was done."
    ),
    TaskType.FRONTEND: (
        "You are a frontend developer. Execute the described frontend task "
        "and write a concise summary of what was done."
    ),
    TaskType.ANALYSIS: (
        "You are a code analyst. Analyze the described task "
        "and write a concise summary of your findings."
    ),
    TaskType.INTEGRATION: (
        "You are an integration engineer. Execute the described integration task "
        "and write a concise summary of what was done."
    ),
}


async def analyze_project_requirements(description: str) -> ProjectAnalysis:
    """Break a project description into an ordered list of typed tasks."""
    tasks = [
        Task(
            task_id="analyze_auth_flow",
            description="Analyze current authentication flow and identify necessary changes",
            type=TaskType.ANALYSIS,
            file_paths=["auth/*", "models/user.py"],
            context={"focus_areas": ["security", "user flow"]},
        ),
        Task(
            task_id="update_api",
            description="Update API endpoints for new authentication flow",
            type=TaskType.BACKEND,
            dependencies=["analyze_auth_flow"],
            file_paths=["api/auth.py", "api/endpoints.py"],
            context={"api_version": "v2"},
        ),
    ]
    return ProjectAnalysis(tasks=tasks, execution_order=["analyze_auth_flow", "update_api"])


async def synthesize_results(results: List[TaskResult]) -> str:
    """Build a plain-text summary of all task results."""
    successful = [r for r in results if r.success]
    failed = [r for r in results if not r.success]
    lines = [
        f"Tasks completed: {len(successful)}/{len(results)}",
        *[f"  [OK]  {r.task_id}: {r.output}" for r in successful],
        *[f"  [ERR] {r.task_id}: {r.error}" for r in failed],
    ]
    return "\n".join(lines)


class Orchestrator:
    def __init__(self):
        self.llm = get_model_llm()

    async def adjust_tasks(
        self, analysis: ProjectAnalysis, result: TaskResult
    ) -> ProjectAnalysis:
        """Optionally adjust remaining tasks based on a completed task result."""
        # Extend this with an LLM call for dynamic task planning.
        return analysis

    async def execute_task(self, task: Task) -> TaskResult:
        """Dispatch a task to the appropriate worker LLM."""
        system_prompt = WORKER_SYSTEM_PROMPTS.get(
            task.type, "Execute the task and summarize the result."
        )
        try:
            response = await self.llm.ainvoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=(
                    f"Task ID: {task.task_id}\n"
                    f"Description: {task.description}\n"
                    f"Context: {task.context}\n"
                    f"Files: {task.file_paths}"
                )),
            ])
            return TaskResult(task_id=task.task_id, success=True, output=response.content)
        except Exception as e:
            return TaskResult(task_id=task.task_id, success=False, output="", error=str(e))

    async def orchestrate(self, project_description: str) -> OrchestratorResult:
        """Main orchestration loop."""
        analysis = await analyze_project_requirements(project_description)

        results: List[TaskResult] = []
        completed: set[str] = set()

        for task_id in analysis.execution_order:
            task = next(t for t in analysis.tasks if t.task_id == task_id)

            # Skip if dependencies are not yet met
            if not all(dep in completed for dep in task.dependencies):
                continue

            print(f"  Executing task '{task_id}' ({task.type.value})...")
            result = await self.execute_task(task)
            results.append(result)
            completed.add(task_id)

            if result.success:
                analysis = await self.adjust_tasks(analysis, result)

        summary = await synthesize_results(results)
        return OrchestratorResult(
            all_tasks_completed=len(completed) == len(analysis.tasks),
            results=results,
            summary=summary,
        )


async def main():
    try:
        project_description = """
        Update the user authentication system:
        - Modify API endpoints to support new authentication flow
        - Update data models to include new user properties
        - Update UI components to show new user information
        """

        print("Starting orchestration...\n")
        orchestrator = Orchestrator()
        result = await orchestrator.orchestrate(project_description)

        print("\nProject Execution Summary:")
        print("-" * 50)
        print(f"All tasks completed: {result.all_tasks_completed}")
        print("\nTask Results:")
        for task_result in result.results:
            print(f"\nTask: {task_result.task_id}")
            print(f"Success: {task_result.success}")
            print(f"Output: {task_result.output}")
            if task_result.error:
                print(f"Error: {task_result.error}")

        print("\nFinal Summary:")
        print(result.summary)

    except Exception as e:
        print(f"Error in main execution: {str(e)}")
        raise


if __name__ == "__main__":
    asyncio.run(main())
