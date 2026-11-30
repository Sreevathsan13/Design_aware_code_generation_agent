
"""
Constraint-Governed LangGraph Workflow
======================================

Generation-only software pipeline using large language models.
Repair implementations remain available but are not scheduled here.

Pipeline
--------
START
  |
  v
Requirement Analyzer
  |
  v
Requirement Governance Gate
  |
  v
Architecture Reasoner
  |
  v
Architecture Governance Gate
  |
  v
GoF Pattern Reasoner
  |
  v
Pattern Governance Gate
  |
  v
Project Designer
  |
  v
Project Design Governance Gate
  |
  v
Code Generator
  |
  v
Code Generation Governance Gate
  |
  v
Tester
  |
  +-- Accepted ------------------------> Evaluator
  |
  +-- Blocked / inconclusive ----------> Evaluator
  |
  +-- Verified execution failure -----> Evaluator
                                          |
                                          v
                                         END

All normal terminal paths pass through Evaluator.

The Reviewer alone increments refinement_attempts after an
accepted source revision. Graph routing never increments it.

Generated-code execution is delegated exclusively to Tester,
which must independently enforce its execution restrictions.

A successful governance result is not a formal proof of
semantic correctness or architecture preservation.
"""

from __future__ import annotations

import re
from agent.diagnostics import get_logger, safe_text, observed_router
from typing import Any

from langgraph.graph import StateGraph, START, END

from agent.state import AgentState

from agent.nodes.analyzer import analyze_requirement
from agent.nodes.architect import reason_architecture
from agent.nodes.pattern_reasoner import select_pattern
from agent.nodes.project_designer import design_project
from agent.nodes.code_generator import generate_code

from agent.nodes.tester import (
    run_tests,
    compute_project_fingerprint,
)

from agent.nodes.reviewer import (
    refine_code,
    MAX_REFINEMENT_CYCLES,
)

from agent.nodes.evaluator import evaluate_solution


# ============================================================
# CONFIGURATION
# ============================================================

MAX_REFINEMENT_ATTEMPTS = MAX_REFINEMENT_CYCLES


# ============================================================
# LOGGING
# ============================================================

def _print_router(
    title: str,
    message: str,
) -> None:
    get_logger('ROUTER').info('%s | %s', title, safe_text(message))



def _route(
    gate: str,
    message: str,
    destination: str,
) -> str:
    _print_router(
        gate,
        message + f"\nDestination: {destination}",
    )
    return destination


# ============================================================
# SAFE HELPERS
# ============================================================

def _as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _safe_int(
    value: Any,
    default: int = 0,
) -> int:
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0
    ):
        return value
    return default


def _get_refinement_attempts(
    state: AgentState,
) -> int:
    return _safe_int(
        state.get("refinement_attempts")
    )


def _get_validation_errors(
    validation: Any,
) -> list[str]:
    errors = _as_dict(validation).get("errors")

    if not isinstance(errors, list):
        return []

    return [
        str(error)
        for error in errors
        if str(error).strip()
    ]


def _format_errors(
    errors: Any,
    heading: str,
) -> str:
    if not isinstance(errors, list) or not errors:
        return ""

    return (
        f"\n\n{heading}:\n"
        + "\n".join(
            f"  - {error}"
            for error in errors[:20]
        )
    )


def _governance_passed(
    verdict: Any,
) -> bool:
    return (
        isinstance(verdict, dict)
        and verdict.get("valid") is True
    )


def _embedded_validation(
    structured: Any,
) -> dict:
    return _as_dict(
        _as_dict(structured).get("validation")
    )


def _normalized_status(
    value: Any,
) -> str:
    if not isinstance(value, str):
        return ""

    return value.strip().lower()


def _valid_fingerprint(
    value: Any,
) -> bool:
    return (
        isinstance(value, str)
        and re.fullmatch(
            r"[0-9a-f]{64}",
            value,
        ) is not None
    )


def _current_fingerprint(
    state: AgentState,
) -> str | None:
    files = state.get("generated_files")

    if not isinstance(files, dict) or not files:
        return None

    if any(
        not isinstance(path, str)
        or not isinstance(content, str)
        for path, content in files.items()
    ):
        return None

    try:
        fingerprint = compute_project_fingerprint(
            files
        )
    except Exception:
        return None

    return (
        fingerprint
        if _valid_fingerprint(fingerprint)
        else None
    )


def _safe_project_path(
    path: Any,
) -> bool:
    if not isinstance(path, str):
        return False

    if (
        not path
        or path != path.strip()
        or path.startswith(("/", "\\"))
        or "\\" in path
        or re.match(r"^[A-Za-z]:", path)
        or any(ord(char) < 32 for char in path)
    ):
        return False

    parts = path.split("/")

    return not any(
        part in {"", ".", ".."}
        for part in parts
    )


def _approved_file_paths(
    state: AgentState,
) -> set[str] | None:
    design = _as_dict(
        state.get("project_design_structured")
    )

    specifications = design.get("files")

    if (
        not isinstance(specifications, list)
        or not specifications
    ):
        return None

    paths = set()

    for specification in specifications:
        if not isinstance(specification, dict):
            return None

        path = specification.get("path")

        if not _safe_project_path(path):
            return None

        if path in paths:
            return None

        paths.add(path)

    return paths


def _generation_accepted(
    state: AgentState,
    *,
    require_revision: bool,
) -> tuple[bool, str]:
    """
    Verify that current generated files match the
    approved design and project generation governance.

    For a repaired project, additionally require a
    source-revision-bound governance decision.
    """
    files = state.get("generated_files")
    diagnostics = _as_dict(
        state.get("generation_diagnostics")
    )
    project_governance = _as_dict(
        diagnostics.get("project_governance")
    )

    if not isinstance(files, dict) or not files:
        return False, "No generated source files exist."

    if any(
        not _safe_project_path(path)
        or not isinstance(content, str)
        for path, content in files.items()
    ):
        return (
            False,
            "Generated files contain unsafe paths "
            "or non-text content.",
        )

    approved_paths = _approved_file_paths(state)

    if approved_paths is None:
        return (
            False,
            "Approved project file contract is unavailable.",
        )

    if set(files) != approved_paths:
        return (
            False,
            "Generated files do not match the approved "
            "project design file contract.",
        )

    if (
        diagnostics.get("valid") is not True
        or diagnostics.get("complete") is not True
    ):
        return (
            False,
            "Generation diagnostics are invalid or incomplete.",
        )

    if (
        project_governance.get("valid") is not True
        or project_governance.get("complete") is not True
    ):
        return (
            False,
            "Project-level Generation Governance "
            "has not accepted the project.",
        )

    expected = diagnostics.get("expected_files")

    if expected is not None:
        if (
            not isinstance(expected, list)
            or any(
                not isinstance(path, str)
                for path in expected
            )
            or len(expected) != len(set(expected))
            or set(expected) != approved_paths
        ):
            return (
                False,
                "Generation inventory conflicts with "
                "the approved file contract.",
            )

    if require_revision:
        fingerprint = _current_fingerprint(state)

        if fingerprint is None:
            return (
                False,
                "Current project fingerprint is unavailable.",
            )

        if diagnostics.get("source_revision") != fingerprint:
            return (
                False,
                "Generation Governance is not bound "
                "to the current repaired source revision.",
            )

    return True, "Generation Governance accepted."


def _revision_verified(
    state: AgentState,
    details: dict,
) -> bool:
    """
    Verify test evidence against the exact current
    source revision.

    Require the same before/after snapshot fingerprints
    used by Evaluation Governance.
    """
    current = _current_fingerprint(state)

    if current is None:
        return False

    return (
        details.get(
            "tested_project_fingerprint"
        ) == current
        and details.get(
            "project_fingerprint_before_execution"
        ) == current
        and details.get(
            "project_fingerprint_after_execution"
        ) == current
        and details.get(
            "source_revision_verified"
        ) is True
        and details.get(
            "source_revision_unchanged"
        ) is True
    )


def _executed_failures(
    details: dict,
) -> list[dict]:
    records = _as_list(
        details.get("command_results")
    )

    return [
        record
        for record in records
        if (
            isinstance(record, dict)
            and record.get("phase") in {"build", "test"}
            and record.get("executed") is True
            and record.get("passed") is False
        )
    ]


def _accepted_test_evidence(
    details: dict,
) -> bool:
    governance = _as_dict(
        details.get("test_governance")
    )

    records = [
        record
        for record in _as_list(
            details.get("command_results")
        )
        if isinstance(record, dict)
    ]

    executed = [
        record
        for record in records
        if record.get("executed") is True
    ]

    test_records = [
        record
        for record in executed
        if record.get("phase") == "test"
    ]

    return (
        _normalized_status(
            details.get("status")
        ) == "passed"
        and governance.get("valid") is True
        and governance.get("accepted") is True
        and governance.get(
            "acceptance_level"
        ) == "tests_passed"
        and details.get(
            "project_materialized"
        ) is True
        and details.get(
            "tests_executed"
        ) is True
        and bool(test_records)
        and all(
            record.get("passed") is True
            for record in executed
        )
    )


def _repair_approval_matches(
    state: AgentState,
) -> bool:
    """
    Require accepted repair metadata to refer to the
    exact current generated project.
    """
    review = _as_dict(
        state.get("review_structured")
    )

    project = _as_dict(
        review.get("project_governance")
    )

    proposal = _as_dict(
        review.get("proposal_governance")
    )

    fingerprint = _current_fingerprint(state)

    original = review.get(
        "original_project_fingerprint"
    )

    return (
        fingerprint is not None
        and _normalized_status(
            review.get("status")
        ) == "refined"
        and review.get("requires_retest") is True
        and review.get(
            "repair_accepted_for_retest"
        ) is True
        and proposal.get("valid") is True
        and proposal.get("accepted") is True
        and project.get("valid") is True
        and project.get(
            "accepted_for_retest"
        ) is True
        and review.get(
            "approved_project_fingerprint"
        ) == fingerprint
        and project.get(
            "approved_project_fingerprint"
        ) == fingerprint
        and _valid_fingerprint(original)
        and original != fingerprint
    )


# ============================================================
# REQUIREMENT GOVERNANCE GATE
# ============================================================

@observed_router
def route_after_requirement_analysis(
    state: AgentState,
) -> str:
    gate = "REQUIREMENT GOVERNANCE GATE"

    governance = _as_dict(
        state.get("requirement_governance")
    )

    analysis = _as_dict(
        state.get("analysis_structured")
    )

    if not _governance_passed(governance):
        return _route(
            gate,
            "Requirement governance rejected the analysis."
            + _format_errors(
                _get_validation_errors(governance),
                "Requirement errors",
            ),
            "evaluate_solution",
        )

    if not analysis:
        return _route(
            gate,
            "Accepted requirement model is missing.",
            "evaluate_solution",
        )

    functional_reqs = analysis.get(
        "functional_reqs"
    )

    if (
        not isinstance(functional_reqs, list)
        or not functional_reqs
    ):
        return _route(
            gate,
            "No functional requirements were accepted.",
            "evaluate_solution",
        )

    embedded = _embedded_validation(analysis)

    if (
        embedded
        and embedded.get("valid") is not True
    ):
        return _route(
            gate,
            "Embedded requirement validation conflicts "
            "with Requirement Governance.",
            "evaluate_solution",
        )

    return _route(
        gate,
        "Requirement governance accepted.\n"
        f"Functional requirements: {len(functional_reqs)}",
        "reason_architecture",
    )


# ============================================================
# ARCHITECTURE GOVERNANCE GATE
# ============================================================

@observed_router
def route_after_architecture(
    state: AgentState,
) -> str:
    gate = "ARCHITECTURE GOVERNANCE GATE"

    if 'architecture_governance' in state and not _governance_passed(_as_dict(state.get('architecture_governance'))):
        return _route(gate, 'Latest architecture proposal rejected.' + _format_errors(
            _get_validation_errors(_as_dict(state.get('architecture_governance'))), 'Architecture errors'), 'evaluate_solution')

    architecture = _as_dict(
        state.get("architecture_structured")
    )

    if not architecture:
        return _route(
            gate,
            "Structured architecture is missing.",
            "evaluate_solution",
        )

    validation = _embedded_validation(
        architecture
    )

    if not _governance_passed(validation):
        return _route(
            gate,
            "Architecture failed deterministic governance."
            + _format_errors(
                _get_validation_errors(validation),
                "Architecture errors",
            ),
            "evaluate_solution",
        )

    return _route(
        gate,
        "Architecture governance accepted.",
        "select_pattern",
    )


# ============================================================
# PATTERN GOVERNANCE GATE
# ============================================================

@observed_router
def route_after_pattern_selection(
    state: AgentState,
) -> str:
    gate = "PATTERN GOVERNANCE GATE"

    pattern_details = _as_dict(
        state.get("pattern_details")
    )

    if not pattern_details:
        return _route(
            gate,
            "Pattern reasoning evidence is missing.",
            "evaluate_solution",
        )

    validation = _embedded_validation(
        pattern_details
    )

    if not _governance_passed(validation):
        return _route(
            gate,
            "GoF pattern selection failed governance."
            + _format_errors(
                _get_validation_errors(validation),
                "Pattern errors",
            ),
            "evaluate_solution",
        )

    return _route(
        gate,
        "Pattern governance accepted.",
        "design_project",
    )


# ============================================================
# PROJECT DESIGN GOVERNANCE GATE
# ============================================================

@observed_router
def route_after_project_design(
    state: AgentState,
) -> str:
    gate = "PROJECT DESIGN GOVERNANCE GATE"

    validation = _as_dict(
        state.get("project_design_validation")
    )

    design = _as_dict(
        state.get("project_design_structured")
    )

    if not _governance_passed(validation):
        return _route(
            gate,
            "Project design failed governance."
            + _format_errors(
                _get_validation_errors(validation),
                "Project design errors",
            ),
            "evaluate_solution",
        )

    if not design:
        return _route(
            gate,
            "Approved project design is missing.",
            "evaluate_solution",
        )

    project_name = design.get("project_name")

    if (
        not isinstance(project_name, str)
        or not project_name.strip()
    ):
        return _route(
            gate,
            "Project name is missing.",
            "evaluate_solution",
        )

    specifications = design.get("files")

    if (
        not isinstance(specifications, list)
        or not specifications
    ):
        return _route(
            gate,
            "Approved file contract is missing.",
            "evaluate_solution",
        )

    paths = set()

    for index, specification in enumerate(
        specifications
    ):
        if not isinstance(specification, dict):
            return _route(
                gate,
                f"Malformed file specification: {index}",
                "evaluate_solution",
            )

        path = specification.get("path")
        purpose = specification.get("purpose")

        if (
            not _safe_project_path(path)
            or not isinstance(purpose, str)
            or not purpose.strip()
            or path in paths
        ):
            return _route(
                gate,
                "Invalid, unsafe, or duplicate "
                "file specification.",
                "evaluate_solution",
            )

        paths.add(path)

    reported_count = validation.get("file_count")

    if (
        reported_count is not None
        and (
            not isinstance(reported_count, int)
            or isinstance(reported_count, bool)
            or reported_count != len(specifications)
        )
    ):
        return _route(
            gate,
            "Approved file count does not match "
            "the project design.",
            "evaluate_solution",
        )

    return _route(
        gate,
        "Project design governance accepted.\n"
        f"Project: {project_name}\n"
        f"Authorized files: {len(paths)}",
        "generate_code",
    )


# ============================================================
# CODE GENERATION GOVERNANCE GATE
# ============================================================

@observed_router
def route_after_generation(
    state: AgentState,
) -> str:
    gate = "CODE GENERATION GOVERNANCE GATE"

    accepted, reason = _generation_accepted(
        state,
        require_revision=False,
    )

    if not accepted:
        return _route(
            gate,
            reason
            + _format_errors(
                _get_validation_errors(
                    state.get(
                        "generation_diagnostics"
                    )
                ),
                "Generation errors",
            ),
            "evaluate_solution",
        )

    files = _as_dict(
        state.get("generated_files")
    )

    return _route(
        gate,
        "Code generation governance accepted.\n"
        f"Generated files: {len(files)}",
        "run_tests",
    )


# ============================================================
# TEST GOVERNANCE GATE
# ============================================================

@observed_router
def route_after_tests(
    state: AgentState,
) -> str:
    """
    Accepted tests -> Evaluator.

    Blocked or inconclusive evidence -> Evaluator.

    Verified executed build/test failure -> Evaluator.
    Automatic repair is disabled in generation-only execution.
    """
    gate = "TEST GOVERNANCE GATE"

    details = _as_dict(
        state.get("test_details")
    )

    if not details:
        return _route(
            gate,
            "Tester returned no structured evidence.",
            "evaluate_solution",
        )

    status = _normalized_status(
        details.get("status")
    )

    attempts = _get_refinement_attempts(state)

    if not _revision_verified(state, details):
        return _route(
            gate,
            "Tester evidence is not bound to the "
            "current unchanged source revision.",
            "evaluate_solution",
        )

    # An accepted repair must be independently retested.
    if attempts > 0 and not _repair_approval_matches(
        state
    ):
        return _route(
            gate,
            "Previously accepted repair evidence "
            "does not match the current project.",
            "evaluate_solution",
        )

    # Success is governed by both the Tester's decision
    # and the actual recorded execution evidence.
    if _accepted_test_evidence(details):
        return _route(
            gate,
            "Automated tests were accepted for the "
            "current verified source revision.",
            "evaluate_solution",
        )

    # Do not repair blocked or unexecuted projects.
    if status in {
        "blocked",
        "unknown",
        "skipped",
        "not_executed",
    }:
        return _route(
            gate,
            f"Tester status: {status}\n"
            "No executed failure justifies repair.",
            "evaluate_solution",
        )

    if status != "failed":
        return _route(
            gate,
            f"Unaccepted Tester status: "
            f"{status or 'missing'}",
            "evaluate_solution",
        )

    if attempts >= MAX_REFINEMENT_ATTEMPTS:
        return _route(
            gate,
            "Maximum accepted repair cycles reached.\n"
            f"Cycles: {attempts}/{MAX_REFINEMENT_ATTEMPTS}",
            "evaluate_solution",
        )

    failures = _executed_failures(details)

    if not failures:
        return _route(
            gate,
            "No executed failing build/test command "
            "was recorded. Source repair is not justified.",
            "evaluate_solution",
        )

    return _route(
        gate,
        "Verified executed failure detected.\n"
        f"Failed commands: {len(failures)}\n"
        "Automatic repair is disabled for generation-only execution.",
        "evaluate_solution",
    )


# ============================================================
# REPAIR GOVERNANCE GATE
# ============================================================

@observed_router
def route_after_refinement(
    state: AgentState,
) -> str:
    """
    Permit retesting only when:
    - Reviewer accepted a real source change.
    - Proposal Governance accepted the repair.
    - Repaired Project Governance accepted the revision.
    - Generation Governance accepted the repaired files.
    - The approved fingerprint matches current files.
    - Previous test evidence has been invalidated.
    - Reviewer incremented the accepted cycle once.
    """
    gate = "REPAIR GOVERNANCE GATE"

    review = _as_dict(
        state.get("review_structured")
    )

    if not review:
        return _route(
            gate,
            "Reviewer returned no structured result.",
            "evaluate_solution",
        )

    status = _normalized_status(
        review.get("status")
    )

    if status != "refined":
        return _route(
            gate,
            f"Reviewer status: {status or 'unknown'}\n"
            "No accepted repair is available.",
            "evaluate_solution",
        )

    if not _repair_approval_matches(state):
        return _route(
            gate,
            "Repair approval, source changes, or "
            "revision fingerprints are inconsistent.",
            "evaluate_solution",
        )

    refined_files = _as_list(
        review.get("refined_files")
    )

    created_files = _as_list(
        review.get("created_files")
    )

    changed_count = (
        len(refined_files)
        + len(created_files)
    )

    if changed_count <= 0:
        return _route(
            gate,
            "No source changes were recorded.",
            "evaluate_solution",
        )

    accepted, reason = _generation_accepted(
        state,
        require_revision=True,
    )

    if not accepted:
        return _route(
            gate,
            "Repaired project lacks fresh accepted "
            "Generation Governance.\n" + reason,
            "evaluate_solution",
        )

    attempts = _get_refinement_attempts(state)

    review_attempts = review.get(
        "refinement_attempts"
    )

    if (
        attempts < 1
        or attempts > MAX_REFINEMENT_ATTEMPTS
        or review_attempts != attempts
    ):
        return _route(
            gate,
            "Reviewer refinement cycle count is "
            "inconsistent with graph state.",
            "evaluate_solution",
        )

    # Prior test evidence must be invalidated after
    # source files change. Do not allow a stale result
    # to certify a newly repaired project.
    details = _as_dict(
        state.get("test_details")
    )

    current_fingerprint = _current_fingerprint(
        state
    )

    if (
        details.get(
            "source_revision_verified"
        ) is True
        or details.get(
            "tested_project_fingerprint"
        ) == current_fingerprint
    ):
        return _route(
            gate,
            "Previous test evidence was not invalidated "
            "after the source revision changed.",
            "evaluate_solution",
        )

    return _route(
        gate,
        "Governed repair accepted.\n"
        f"Changed files: {changed_count}\n"
        f"Accepted repair cycles: {attempts}\n"
        "Returning to Tester for independent retesting.",
        "retest",
    )


# ============================================================
# GRAPH CONSTRUCTION
# ============================================================

def build_graph():
    """
    Build and compile the governed workflow.

    Every normal terminal route passes through
    evaluate_solution before END.
    """
    graph = StateGraph(AgentState)

    graph.add_node(
        "analyze_requirement",
        analyze_requirement,
    )

    graph.add_node(
        "reason_architecture",
        reason_architecture,
    )

    graph.add_node(
        "select_pattern",
        select_pattern,
    )

    graph.add_node(
        "design_project",
        design_project,
    )

    graph.add_node(
        "generate_code",
        generate_code,
    )

    graph.add_node(
        "run_tests",
        run_tests,
    )

    graph.add_node(
        "evaluate_solution",
        evaluate_solution,
    )

    graph.add_edge(
        START,
        "analyze_requirement",
    )

    graph.add_conditional_edges(
        "analyze_requirement",
        route_after_requirement_analysis,
        {
            "reason_architecture": "reason_architecture",
            "evaluate_solution": "evaluate_solution",
        },
    )

    graph.add_conditional_edges(
        "reason_architecture",
        route_after_architecture,
        {
            "select_pattern": "select_pattern",
            "evaluate_solution": "evaluate_solution",
        },
    )

    graph.add_conditional_edges(
        "select_pattern",
        route_after_pattern_selection,
        {
            "design_project": "design_project",
            "evaluate_solution": "evaluate_solution",
        },
    )

    graph.add_conditional_edges(
        "design_project",
        route_after_project_design,
        {
            "generate_code": "generate_code",
            "evaluate_solution": "evaluate_solution",
        },
    )

    graph.add_conditional_edges(
        "generate_code",
        route_after_generation,
        {
            "run_tests": "run_tests",
            "evaluate_solution": "evaluate_solution",
        },
    )

    graph.add_conditional_edges(
        "run_tests",
        route_after_tests,
        {
            "evaluate_solution": "evaluate_solution",
        },
    )

    graph.add_edge(
        "evaluate_solution",
        END,
    )

    return graph.compile()


# ============================================================
# STREAMING GRAPH
# ============================================================

def build_graph_with_streaming():
    """
    Return the same compiled governed workflow for
    Streamlit or other streaming consumers.

    Example:

        graph = build_graph_with_streaming()

        for update in graph.stream(
            initial_state,
            stream_mode="updates",
        ):
            # Render update in the client; backend logs contain diagnostics only.

    Streaming preserves all governance gates,
    refinement limits, and terminal behavior.
    """
    return build_graph()
