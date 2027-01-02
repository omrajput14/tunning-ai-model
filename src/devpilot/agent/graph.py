"""The agent loop as a LangGraph state machine.

reproduce -> plan -> code -> verify --(tests pass)--> critic --(approved or out of attempts)--> finalize
                       ^        |                       |
                       |   (tests fail)            (rejected)
                       +--------+-----------------------+
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from devpilot.agent import prompts
from devpilot.agent.reflector import format_lessons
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
    attempt_history: list[str]
    lessons: list[str]
    conversations: list[dict]
    coder_notes: str
    test_passed: bool
    test_output: str
    critic_approved: bool
    critic_feedback: str
    status: str
    diff: str


def parse_critic_verdict(text: str) -> tuple[bool, str]:
    """Parse an APPROVE / REJECT verdict from the critic LLM reply."""
    stripped = text.strip()
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if lines:
        first = lines[0].strip("*` ")
        upper = first.upper()
        if upper.startswith("APPROVE"):
            return True, stripped
        if upper.startswith("REJECT"):
            reason = re.sub(r"^REJECT\s*:?\s*", "", first, flags=re.IGNORECASE).strip()
            if not reason and len(lines) > 1:
                reason = " ".join(lines[1:]).strip()
            return False, reason or stripped

    if re.search(r"\bREJECT\b", stripped, re.IGNORECASE):
        return False, stripped
    if re.search(r"\bAPPROVE\b", stripped, re.IGNORECASE):
        return True, stripped
    return False, f"Unclear critic verdict: {stripped[:200]}"


def _is_test_path(rel_path: str) -> bool:
    parts = Path(rel_path).parts
    name = parts[-1]
    return "tests" in parts or name.startswith("test_") or name.endswith("_test.py")


def localize_files(ws: Workspace, plan: str, test_output: str, max_files: int = 5) -> list[str]:
    """Return repo files mentioned in the plan (prioritizing non-test files) and test output."""
    repo_files = [str(p.relative_to(ws.root)) for p in ws.iter_files()]
    basename_counts = Counter(Path(f).name for f in repo_files)

    def find_mentioned(text: str) -> list[str]:
        hits: list[tuple[int, str]] = []
        for rel in repo_files:
            idx = text.find(rel)
            if idx == -1 and basename_counts[Path(rel).name] == 1:
                idx = text.find(Path(rel).name)
            if idx != -1:
                hits.append((idx, rel))
        hits.sort(key=lambda item: item[0])
        return [rel for _, rel in hits]

    plan_hits = find_mentioned(plan)
    plan_ordered = [f for f in plan_hits if not _is_test_path(f)] + [f for f in plan_hits if _is_test_path(f)]
    test_hits = find_mentioned(test_output)

    chosen: list[str] = []
    for rel in plan_ordered + test_hits:
        if rel not in chosen:
            chosen.append(rel)
            if len(chosen) >= max_files:
                break
    return chosen


def _format_file_context(ws: Workspace, paths: list[str], max_chars: int = 12_000) -> str:
    blocks: list[str] = []
    total = 0
    for rel in paths:
        try:
            body = ws.read_file(rel, start_line=1, end_line=200)
        except OSError:
            continue
        block = f"=== {rel} ===\n{body}"
        if blocks and total + len(block) > max_chars:
            break
        if len(block) > max_chars:
            block = block[:max_chars] + "\n... [truncated]"
        blocks.append(block)
        total += len(block)
    return "\n\n".join(blocks)


def build_graph(
    llm,
    *,
    use_docker: bool,
    image: str,
    max_attempts: int = 3,
    max_tool_steps: int = 15,
    tool_schemas: list[dict] | None = None,
    dispatcher: Callable[[str, dict], str] | None = None,
):
    def tests(state: AgentState):
        return run_tests(
            state["workdir"], state.get("test_cmd", DEFAULT_TEST_CMD), use_docker=use_docker, image=image
        )

    def reproduce(state: AgentState) -> dict:
        result = tests(state)
        return {
            "baseline_passed": result.passed,
            "test_output": result.output,
            "attempts": 0,
            "tool_steps": 0,
            "attempt_history": [],
            "conversations": [],
            "critic_approved": False,
            "critic_feedback": "",
        }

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
        active_schemas = tool_schemas if tool_schemas is not None else TOOL_SCHEMAS
        dispatch = dispatcher or make_dispatcher(ws, lambda: tests(state))
        attempt = state["attempts"] + 1
        localized = localize_files(ws, state.get("plan", ""), state.get("test_output", ""))
        file_context = _format_file_context(ws, localized)

        parts = [f"Issue:\n{state['issue']}", f"Plan:\n{state['plan']}"]
        lessons_text = format_lessons(list(state.get("lessons") or []))
        if lessons_text:
            parts.append("Learned lessons from prior tasks:\n" + lessons_text)
        if file_context:
            parts.append(
                "Relevant files (exact current contents — omit line-number prefixes like '   6 | ' when calling replace_in_file):\n"
                + file_context
            )
        history = list(state.get("attempt_history") or [])
        if history:
            parts.append("Previous attempts:\n" + "\n".join(history))
        if attempt > 1:
            current_diff = workspace_diff(state["workdir"]).strip()
            if current_diff:
                if len(current_diff) > 4_000:
                    current_diff = current_diff[:4_000] + "\n... [truncated]"
                parts.append("Current patch so far (git diff):\n" + current_diff)
        if state.get("critic_feedback"):
            parts.append("Critic feedback from previous attempt (address this):\n" + state["critic_feedback"])
        parts.append(f"Latest test output (attempt {attempt} of {max_attempts}):\n{state['test_output']}")

        messages = [{"role": "system", "content": prompts.CODER}, {"role": "user", "content": "\n\n".join(parts)}]

        steps, notes = 0, ""
        action_log: list[str] = []
        for steps in range(1, max_tool_steps + 1):
            reply = llm.chat(messages, tools=active_schemas)
            messages.append(reply.as_message())
            notes = reply.content
            if not reply.tool_calls:
                break
            for call in reply.tool_calls:
                result = dispatch(call.name, call.arguments)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
                first_line = result.splitlines()[0][:120] if result else "ok"
                target = call.arguments.get("path", "")
                action_log.append(f"{call.name}({target}) -> {first_line}")

        summary_bits = [f"Attempt {attempt}:"]
        if action_log:
            summary_bits.append("actions=" + "; ".join(action_log))
        if notes.strip():
            summary_bits.append("notes=" + notes.strip().splitlines()[0][:160])
        history.append(" ".join(summary_bits))
        conversations = list(state.get("conversations") or [])
        conversations.append({"attempt": attempt, "messages": messages})

        return {
            "attempts": attempt,
            "tool_steps": state["tool_steps"] + steps,
            "attempt_history": history,
            "conversations": conversations,
            "coder_notes": notes,
        }

    def verify(state: AgentState) -> dict:
        result = tests(state)
        return {"test_passed": result.passed, "test_output": result.output}

    def critic(state: AgentState) -> dict:
        history = list(state.get("attempt_history") or [])
        diff = workspace_diff(state["workdir"])
        if not diff.strip():
            feedback = "The patch is empty; no files were modified."
            history.append(f"Attempt {state['attempts']} critic rejected: empty patch")
            return {"critic_approved": False, "critic_feedback": feedback, "attempt_history": history}

        diff_text = diff if len(diff) <= 12_000 else diff[:12_000] + "\n... [truncated]"
        test_text = state.get("test_output", "")
        if len(test_text) > 2_000:
            test_text = "... [truncated]\n" + test_text[-2_000:]

        user = (
            f"Issue:\n{state['issue']}\n\n"
            f"Plan:\n{state.get('plan', '')}\n\n"
            f"Patch (git diff):\n{diff_text}\n\n"
            f"Test output:\n{test_text}"
        )
        reply = llm.chat([{"role": "system", "content": prompts.CRITIC}, {"role": "user", "content": user}])
        approved, feedback = parse_critic_verdict(reply.content)
        if not approved:
            history.append(f"Attempt {state['attempts']} critic rejected: {feedback[:200]}")
        return {
            "critic_approved": approved,
            "critic_feedback": "" if approved else feedback,
            "attempt_history": history,
        }

    def route_after_verify(state: AgentState) -> str:
        if state["test_passed"]:
            return "critic"
        if state["attempts"] >= max_attempts:
            return "finalize"
        return "code"

    def route_after_critic(state: AgentState) -> str:
        if state.get("critic_approved") or state["attempts"] >= max_attempts:
            return "finalize"
        return "code"

    def finalize(state: AgentState) -> dict:
        return {
            "status": "resolved" if (state.get("test_passed") and state.get("critic_approved")) else "failed",
            "diff": workspace_diff(state["workdir"]),
        }

    graph = StateGraph(AgentState)
    graph.add_node("reproduce", reproduce)
    graph.add_node("plan", plan)
    graph.add_node("code", code)
    graph.add_node("verify", verify)
    graph.add_node("critic", critic)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "reproduce")
    graph.add_edge("reproduce", "plan")
    graph.add_edge("plan", "code")
    graph.add_edge("code", "verify")
    graph.add_conditional_edges("verify", route_after_verify, {"critic": "critic", "code": "code", "finalize": "finalize"})
    graph.add_conditional_edges("critic", route_after_critic, {"code": "code", "finalize": "finalize"})
    graph.add_edge("finalize", END)
    return graph.compile()
