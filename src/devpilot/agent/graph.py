"""The agent loop as a LangGraph state machine.

reproduce -> plan -> code -> verify --(tests pass or out of attempts)--> finalize
                       ^         |
                       +---------+ (tests still failing)
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from devpilot.agent import prompts
from devpilot.config import DEFAULT_TEST_CMD
from devpilot.tools.registry import TOOL_SCHEMAS, make_dispatcher
from devpilot.tools.repo import Workspace, workspace_diff
from devpilot.tools.sandbox import run_tests


class AgentState(TypedDict, total=False):
    issue: str
    workdir: str
    test_cmd: str
    baseline_passed: bool
    plan: str
    attempts: int
    tool_steps: int
    coder_notes: str
    test_passed: bool
    test_output: str
    status: str
    diff: str


def build_graph(llm, *, use_docker: bool, image: str, max_attempts: int = 3, max_tool_steps: int = 15):
    def tests(state: AgentState):
        return run_tests(
            state["workdir"], state.get("test_cmd", DEFAULT_TEST_CMD), use_docker=use_docker, image=image
        )

    def reproduce(state: AgentState) -> dict:
        result = tests(state)
        return {"baseline_passed": result.passed, "test_output": result.output, "attempts": 0, "tool_steps": 0}

    def plan(state: AgentState) -> dict:
        ws = Workspace(state["workdir"])
        user = (
            f"Issue:\n{state['issue']}\n\n"
            f"Repository files:\n{ws.list_files()}\n\n"
            f"Current test output:\n{state['test_output']}"
        )
        reply = llm.chat([{"role": "system", "content": prompts.PLANNER}, {"role": "user", "content": user}])
        return {"plan": reply.content}

    def code(state: AgentState) -> dict:
        ws = Workspace(state["workdir"])
        dispatch = make_dispatcher(ws, lambda: tests(state))
        attempt = state["attempts"] + 1
        user = (
            f"Issue:\n{state['issue']}\n\n"
            f"Plan:\n{state['plan']}\n\n"
            f"Latest test output (attempt {attempt} of {max_attempts}):\n{state['test_output']}"
        )
        messages = [{"role": "system", "content": prompts.CODER}, {"role": "user", "content": user}]

        steps, notes = 0, ""
        for steps in range(1, max_tool_steps + 1):
            reply = llm.chat(messages, tools=TOOL_SCHEMAS)
            messages.append(reply.as_message())
            notes = reply.content
            if not reply.tool_calls:
                break
            for call in reply.tool_calls:
                result = dispatch(call.name, call.arguments)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

        return {"attempts": attempt, "tool_steps": state["tool_steps"] + steps, "coder_notes": notes}

    def verify(state: AgentState) -> dict:
        result = tests(state)
        return {"test_passed": result.passed, "test_output": result.output}

    def route(state: AgentState) -> str:
        if state["test_passed"] or state["attempts"] >= max_attempts:
            return "finalize"
        return "code"

    def finalize(state: AgentState) -> dict:
        return {
            "status": "resolved" if state["test_passed"] else "failed",
            "diff": workspace_diff(state["workdir"]),
        }

    graph = StateGraph(AgentState)
    graph.add_node("reproduce", reproduce)
    graph.add_node("plan", plan)
    graph.add_node("code", code)
    graph.add_node("verify", verify)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "reproduce")
    graph.add_edge("reproduce", "plan")
    graph.add_edge("plan", "code")
    graph.add_edge("code", "verify")
    graph.add_conditional_edges("verify", route, {"code": "code", "finalize": "finalize"})
    graph.add_edge("finalize", END)
    return graph.compile()
