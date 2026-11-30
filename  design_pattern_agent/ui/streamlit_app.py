"""
Design Pattern Agent - Streamlit UI
===================================

Execution modes:
    1. Full pipeline
    2. Engine 1 Only
    3. Engine 2 Only

Engine 2 currently supports:
    - Approved E1 JSON input validation
    - Phase A responsibility ownership planning
    - Independent structural governance
    - Independent semantic governance
    - Experimental evidence collection
    - JSON output export

Phase B and final architecture approval remain unavailable.
"""

import io
import json
import posixpath
import re
import sys
import traceback
import zipfile

from datetime import datetime, timezone
from pathlib import Path

import streamlit as st


# ============================================================
# 1. PROJECT PATH CONFIGURATION
# ============================================================

HERE = Path(__file__).resolve().parent

ROOT = HERE if (HERE / "agent").is_dir() else HERE.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ============================================================
# 2. ENGINE IMPORTS
# ============================================================

from agent.nodes.analyzer import analyze_requirement
from agent.state import AgentState


# ============================================================
# 3. STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Design Pattern Agent",
    page_icon="⬡",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main .block-container {
        max-width: 1120px;
        padding-top: 2rem;
    }

    [data-testid="stSidebar"] {
        background: #111116;
    }

    [data-testid="stExpander"] {
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 4. PIPELINE STAGE CONFIGURATION
# ============================================================

STAGES = [
    ("analyze_requirement", "Requirements"),
    ("reason_architecture", "Architecture"),
    ("select_pattern", "GoF Patterns"),
    ("design_project", "Project Design"),
    ("generate_code", "Code Generation"),
    ("run_tests", "Build & Test"),
    ("refine_code", "Repair"),
    ("evaluate_solution", "Final Evaluation"),
]

LABELS = dict(STAGES)

ARTIFACTS = {
    "analyze_requirement": (
        "analysis_structured",
        "analysis",
    ),
    "reason_architecture": (
        "architecture_structured",
        "architecture",
    ),
    "select_pattern": (
        "pattern_details",
        "selected_pattern",
    ),
    "design_project": (
        "project_design_structured",
        "project_design",
    ),
    "generate_code": (
        "generated_files",
        None,
    ),
    "run_tests": (
        "test_details",
        "test_results",
    ),
    "refine_code": (
        "review_structured",
        "review",
    ),
    "evaluate_solution": (
        "evaluation_structured",
        "evaluation",
    ),
}


# ============================================================
# 5. LANGGRAPH INITIALIZATION
# ============================================================

@st.cache_resource
def get_graph():

    from agent.graph import build_graph

    return build_graph()


# ============================================================
# 6. ENGINE VERDICT RESOLUTION
# ============================================================

def verdict(state, node):
    """
    Resolve an engine acceptance verdict.

    Execution completion alone does not establish acceptance.
    """

    flag = None

    if node == "analyze_requirement":

        data = state.get("requirement_governance")

        if isinstance(data, dict):
            flag = data.get("valid")

    elif node == "reason_architecture":

        data = state.get("architecture_governance")

        if isinstance(data, dict):

            status = data.get("status")

            if status == "phase_a_approved_phase_b_pending":

                flag = None

            elif data.get("approved") is True:

                flag = data.get("valid") is True

            elif status in (
                "failed",
                "phase_a_rejected",
                "phase_a_governance_failed",
            ):

                flag = False

    elif node == "select_pattern":

        data = state.get("pattern_details")

        validation = (
            data.get("validation")
            if isinstance(data, dict)
            else None
        )

        if isinstance(validation, dict):
            flag = validation.get("valid")

    elif node == "design_project":

        data = state.get("project_design_validation")

        if isinstance(data, dict):
            flag = data.get("valid")

    elif node == "generate_code":

        data = state.get("generation_diagnostics")

        if isinstance(data, dict) and data:

            flag = (
                data.get("valid") is True
                and data.get("complete") is True
            )

    elif node == "run_tests":

        data = state.get("test_details")

        if isinstance(data, dict) and data:

            governance = data.get("test_governance")

            flag = (
                data.get("status") == "passed"
                and isinstance(governance, dict)
                and governance.get("accepted") is True
                and governance.get("acceptance_level")
                == "tests_passed"
            )

    elif node == "refine_code":

        data = state.get("review_structured")

        if isinstance(data, dict) and data:

            flag = (
                data.get("status") == "refined"
                and data.get("repair_accepted_for_retest")
                is True
            )

    elif node == "evaluate_solution":

        data = state.get("evaluation_structured")

        final = (
            data.get("final_acceptance")
            if isinstance(data, dict)
            else None
        )

        if isinstance(final, dict):
            flag = final.get("accepted")

    if flag is True:
        return "passed"

    if flag is False:
        return "failed"

    return "unknown"


# ============================================================
# 7. SIDEBAR
# ============================================================

def sidebar(state, running=None):

    with st.sidebar:

        st.markdown("### ⬡ Design Pattern Agent")

        st.caption("Governed generation pipeline")


# ============================================================
# 8. ENGINE 1 RESULT RENDERING
# ============================================================

def render_e1_result(result):
    """
    Render Engine 1 canonical requirement analysis.

    Preserve the existing E1 experimental workflow.
    """

    st.subheader("Original input")

    st.text(result.get("requirement", ""))

    canonical = result.get(
        "universal_requirement_governance"
    ) or {}

    projection = result.get(
        "requirement_legacy_projection"
    ) or {}

    final = result.get(
        "requirement_governance"
    ) or {}

    st.subheader("Engine 1 verdicts")

    st.text(
        "Canonical structural validation: "
        + str(
            canonical.get(
                "structural_valid",
                "not run",
            )
        )
    )

    st.text(
        "Canonical governance approval: "
        + str(
            canonical.get(
                "approved",
                "not run",
            )
        )
    )

    st.text(
        "Legacy projection compatibility: "
        + str(
            projection.get(
                "success",
                "not run",
            )
        )
    )

    st.text(
        "Final requirement_governance.valid: "
        + str(
            final.get(
                "valid",
                "not run",
            )
        )
    )

    st.info(
        "Final pipeline acceptance: not evaluated. "
        "Engine 1 Only does not run downstream engines, "
        "build/tests or Final Evaluation."
    )

    if (
        canonical.get("approved") is True
        and projection.get("success") is False
    ):

        st.warning(
            "Canonical model approved, but downstream "
            "legacy compatibility failed. No accepted "
            "legacy analysis is available."
        )

    if final.get("valid") is True:

        st.success(
            "Engine 1 analysis accepted. "
            "This is not final pipeline acceptance."
        )

    else:

        st.error(
            "Engine 1 analysis not accepted."
        )

    accepted = result.get(
        "requirement_model_structured"
    )

    model = (
        accepted
        or result.get("candidate_requirement_model")
        or {}
    )

    st.subheader(
        "Canonical requirement model"
        if accepted
        else "Unapproved canonical candidate"
    )

    st.json(model)

    extraction = result.get(
        "candidate_requirement_extraction"
    ) or {}

    extracted = extraction.get(
        "requirements",
        [],
    )

    for index, requirement in enumerate(
        model.get("requirements", [])
    ):

        with st.container(border=True):

            st.text(
                "Requirement ID: "
                + str(
                    requirement.get(
                        "id",
                        "unavailable",
                    )
                )
            )

            st.text(
                "Statement: "
                + str(
                    requirement.get(
                        "statement",
                        "",
                    )
                )
            )

            st.text(
                "Classifications: "
                + json.dumps(
                    requirement.get(
                        "classifications",
                        [],
                    ),
                    ensure_ascii=False,
                )
            )

            st.text(
                "Modality: "
                + str(
                    requirement.get(
                        "modality",
                        "unspecified",
                    )
                )
            )

            evidence = (
                extracted[index].get(
                    "evidence",
                    {},
                )
                if index < len(extracted)
                else {}
            )

            st.text(
                "Source-unit ID: "
                + str(
                    evidence.get(
                        "source_unit_id",
                        "not supplied",
                    )
                )
            )

            span = requirement.get(
                "source"
            ) or {}

            st.text(
                "Source offsets [start, end): "
                + str(span.get("start"))
                + ", "
                + str(span.get("end"))
            )

            st.text("Exact source quotation:")

            st.text(
                span.get("quote", "")
            )

    st.subheader("Accepted legacy analysis")

    st.json(
        result.get("analysis_structured") or {}
    )

    st.subheader("Errors and warnings")

    diagnostic_fields = [
        (
            "Canonical governance",
            "universal_requirement_governance",
        ),
        (
            "Source anchoring",
            "requirement_evidence_resolution",
        ),
        (
            "Legacy projection",
            "requirement_legacy_projection",
        ),
        (
            "Final E1 governance",
            "requirement_governance",
        ),
    ]

    for label, key in diagnostic_fields:

        with st.expander(label):

            st.json(
                result.get(key) or {}
            )

    st.text(
        "Failure phase: "
        + str(
            result.get(
                "requirement_analysis_failure_phase"
            )
            or "none"
        )
    )

    st.subheader("Attempt history")

    st.json(
        result.get(
            "requirement_analysis_attempts"
        )
        or []
    )

    if result.get("e1_ui_error"):

        st.error(
            "Analyzer invocation could not complete."
        )

        st.text(
            result["e1_ui_error"]
        )


# ============================================================
# 9. ENGINE 2 INPUT VALIDATION
# ============================================================

def validate_e2_input(exported):
    """
    Validate an approved Engine 1 JSON export.

    Reuse the existing architect input validator.

    The UI does not reconstruct requirements,
    modify canonical artifacts or synthesize E1 approval.
    """

    try:

        from agent.nodes.architect import (
            _validate_e1_input,
            _parse_json_response,
        )

        if (
            not isinstance(exported, str)
            or not exported.strip()
        ):

            raise ValueError(
                "Provide the complete Engine 1 output JSON."
            )

        # Parse the complete JSON document.

        envelope = _parse_json_response(
            exported
        )

        # Support direct and wrapped E1 exports.

        e1_state = envelope.get(
            "e1_state",
            envelope,
        )

        if not isinstance(e1_state, dict):

            raise ValueError(
                "E1 output must contain a JSON object."
            )

        # Validate the logs collection before execution.

        logs = e1_state.get(
            "logs",
            [],
        )

        if not isinstance(logs, list):

            raise ValueError(
                "The E1 logs field must be a list."
            )

        # Reuse authoritative E2 input validation.

        canonical = _validate_e1_input(
            e1_state
        )

        return {
            "valid": True,

            "errors": [],

            "checks": {
                "original_requirement_present": True,

                "canonical_model_present": True,

                "canonical_governance_approved": True,

                "canonical_structural_validation": True,

                "final_e1_governance_valid": True,

                "legacy_projection_valid": True,

                "requirement_inventory_valid": True,

                "requirement_count": len(
                    canonical["requirements"]
                ),
            },

            "state": e1_state,
        }

    except Exception as error:

        return {
            "valid": False,

            "errors": [
                str(error)
            ],

            "checks": {},

            "state": None,
        }


# ============================================================
# 10. ENGINE 2 RESULT RENDERING
# ============================================================

def render_e2_result(result):
    """
    Render Engine 2 Phase A experimental results.

    Ownership generation and independent governance
    are displayed separately.

    Phase A approval does not constitute final
    architecture approval.
    """

    st.info(
        "Engine 2 Only currently executes Phase A ownership "
        "planning and independent governance. Phase B and "
        "final pipeline acceptance are not evaluated."
    )

    planning = result.get(
        "architecture_ownership_planning"
    ) or {}

    plan = planning.get(
        "plan"
    ) or {}

    structural = planning.get(
        "structural_validation"
    ) or {}

    semantic = planning.get(
        "semantic_review"
    ) or {}

    governance = result.get(
        "architecture_governance"
    ) or {}

    evidence = result.get(
        "architecture_experiment_evidence"
    ) or {}

    governance_evidence = evidence.get(
        "phase_a_governance"
    ) or {}

    summary = plan.get(
        "summary"
    ) or {}

    status = planning.get(
        "status",
        "not_started",
    )

    # --------------------------------------------------------
    # 10.1 Phase A execution verdict
    # --------------------------------------------------------

    st.subheader(
        "Engine 2 - Phase A Verdict"
    )

    if status == "approved":

        st.success(
            "Phase A ownership plan approved by "
            "independent governance."
        )

    elif status == "rejected":

        st.error(
            "Phase A ownership plan rejected."
        )

    elif status in (
        "failed",
        "governance_failed",
    ):

        st.error(
            "Phase A execution or governance failed."
        )

    elif status == "pending_governance":

        st.warning(
            "Ownership proposals generated. "
            "Independent governance is pending."
        )

    else:

        st.info(
            f"Phase A status: {status}"
        )

    st.caption(
        "An approved ownership plan does not constitute "
        "an approved software architecture."
    )

    # --------------------------------------------------------
    # 10.2 Original requirement
    # --------------------------------------------------------

    with st.expander("Original E1 Requirement"):

        st.text(
            result.get("requirement", "")
        )

    # --------------------------------------------------------
    # 10.3 Ownership planning summary
    # --------------------------------------------------------

    st.subheader(
        "Ownership Planning Summary"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Requirements",
        summary.get(
            "requirement_count",
            "—",
        ),
    )

    col2.metric(
        "Assignments",
        summary.get(
            "assignment_count",
            "—",
        ),
    )

    col3.metric(
        "Logical Owners",
        summary.get(
            "owner_count",
            "—",
        ),
    )

    col4.metric(
        "Unresolved Questions",
        summary.get(
            "unresolved_question_count",
            "—",
        ),
    )

    # --------------------------------------------------------
    # 10.4 LLM execution metrics
    # --------------------------------------------------------

    st.subheader(
        "LLM Execution Metrics"
    )

    generation_calls = result.get(
        "architecture_generation_llm_calls",
        evidence.get("llm_calls"),
    )

    governance_calls = governance_evidence.get(
        "llm_calls",
        planning.get("governance_llm_calls"),
    )

    total_calls = (
        generation_calls + governance_calls
        if type(generation_calls) is int
        and type(governance_calls) is int
        else "—"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Generation Calls",
        generation_calls
        if generation_calls is not None
        else "—",
    )

    col2.metric(
        "Governance Calls",
        governance_calls
        if governance_calls is not None
        else "—",
    )

    col3.metric(
        "Total LLM Calls",
        total_calls,
    )

    generation_duration = evidence.get(
        "duration_seconds"
    )

    governance_duration = governance_evidence.get(
        "duration_seconds"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Generation Time",
        (
            f"{generation_duration:.2f} s"
            if isinstance(
                generation_duration,
                (int, float),
            )
            else "—"
        ),
    )

    col2.metric(
        "Governance Time",
        (
            f"{governance_duration:.2f} s"
            if isinstance(
                governance_duration,
                (int, float),
            )
            else "—"
        ),
    )

    col3.metric(
        "Total Engine Time",
        (
            f"{generation_duration + governance_duration:.2f} s"
            if isinstance(
                generation_duration,
                (int, float),
            )
            and isinstance(
                governance_duration,
                (int, float),
            )
            else "—"
        ),
    )

    st.caption(
        "Total Engine Time represents recorded generation "
        "and governance durations, excluding UI overhead."
    )

    # --------------------------------------------------------
    # 10.5 Governance status
    # --------------------------------------------------------

    st.subheader(
        "Governance Status"
    )

    col1, col2, col3 = st.columns(3)

    structural_valid = structural.get(
        "valid"
    )

    semantic_status = semantic.get(
        "status",
        "not_started",
    )

    independent_governance_recorded = bool(
        governance_evidence
    )

    with col1:

        st.markdown(
            "**Independent Structural Validation**"
        )

        if not independent_governance_recorded:

            st.info("NOT RUN")

        elif structural_valid is True:

            st.success("PASSED")

        elif structural_valid is False:

            st.error("NOT PASSED")

        else:

            st.info("NOT RUN")

    with col2:

        st.markdown(
            "**Semantic Governance**"
        )

        if semantic.get(
            "semantic_approval"
        ) is True:

            st.success("APPROVED")

        elif semantic_status in (
            "rejected",
            "failed",
        ):

            st.error(
                semantic_status.upper()
            )

        else:

            st.info(
                semantic_status.upper()
            )

    with col3:

        st.markdown(
            "**Final Architecture**"
        )

        st.warning("NOT EVALUATED")

    # --------------------------------------------------------
    # 10.6 Requirement ownership assignments
    # --------------------------------------------------------

    st.subheader(
        "Requirement Ownership Assignments"
    )

    assignments = plan.get(
        "requirements"
    ) or []

    if assignments:

        st.dataframe(
            [
                {
                    "Requirement ID": item.get(
                        "requirement_id"
                    ),

                    "Owner": item.get(
                        "owner"
                    ),

                    "Responsibility": item.get(
                        "responsibility"
                    ),
                }

                for item in assignments
            ],

            use_container_width=True,

            hide_index=True,
        )

        for item in assignments:

            requirement_id = item.get(
                "requirement_id",
                "Unknown",
            )

            owner = item.get(
                "owner",
                "Unknown",
            )

            with st.expander(
                f"{requirement_id} - {owner}"
            ):

                st.markdown(
                    "**Original Requirement**"
                )

                st.text(
                    item.get("statement", "")
                )

                st.markdown(
                    "**Assigned Owner**"
                )

                st.text(owner)

                st.markdown(
                    "**Responsibility**"
                )

                st.text(
                    item.get(
                        "responsibility",
                        "",
                    )
                )

                st.markdown(
                    "**Ownership Reason**"
                )

                st.text(
                    item.get(
                        "ownership_reason",
                        "",
                    )
                )

                st.markdown(
                    "**Unresolved Questions**"
                )

                st.json(
                    item.get(
                        "unresolved_questions",
                        [],
                    )
                )

                st.markdown(
                    "**Canonical Source Requirement**"
                )

                st.json(
                    item.get(
                        "source_requirement",
                        {},
                    )
                )

    else:

        st.info(
            "No complete ownership assignments available."
        )

        partial = planning.get(
            "partial_assignments"
        ) or []

        if partial:

            with st.expander(
                "Partial Ownership Assignments"
            ):

                st.json(partial)

    # --------------------------------------------------------
    # 10.7 Logical responsibility owner inventory
    # --------------------------------------------------------

    st.subheader(
        "Logical Responsibility Owners"
    )

    owners = plan.get(
        "owners"
    ) or []

    if owners:

        for owner in owners:

            with st.container(border=True):

                st.text(
                    str(
                        owner.get(
                            "name",
                            "Unknown owner",
                        )
                    )
                )

                st.caption(
                    "Assigned requirements: "
                    + str(
                        len(
                            owner.get(
                                "requirement_ids",
                                [],
                            )
                        )
                    )
                )

                st.markdown(
                    "**Requirement IDs**"
                )

                st.json(
                    owner.get(
                        "requirement_ids",
                        [],
                    )
                )

                st.markdown(
                    "**Responsibilities**"
                )

                for responsibility in owner.get(
                    "responsibilities",
                    [],
                ):

                    st.text(
                        responsibility
                    )

    else:

        st.info(
            "No logical owner inventory available."
        )

    # --------------------------------------------------------
    # 10.8 Independent structural governance
    # --------------------------------------------------------

    st.subheader(
        "Independent Structural Governance"
    )

    if independent_governance_recorded:

        if structural_valid is True:

            st.success(
                "Independent structural validation passed."
            )

        elif structural_valid is False:

            st.error(
                "Independent structural validation "
                "did not establish validity."
            )

        st.json(structural)

        for error in structural.get(
            "errors",
            [],
        ):

            st.error(error)

    else:

        st.info(
            "Independent structural governance has not "
            "been recorded."
        )

        if structural:

            with st.expander(
                "Generator Structural Validation"
            ):

                st.json(structural)

    # --------------------------------------------------------
    # 10.9 Independent semantic governance
    # --------------------------------------------------------

    st.subheader(
        "Independent Semantic Governance"
    )

    reviews = semantic.get(
        "requirement_reviews"
    ) or []

    if reviews:

        accepted_count = sum(
            review.get("verdict") == "accept"
            for review in reviews
        )

        rejected_count = sum(
            review.get("verdict") == "reject"
            for review in reviews
        )

        uncertain_count = sum(
            review.get("verdict") == "uncertain"
            for review in reviews
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Accepted Requirements",
            accepted_count,
        )

        col2.metric(
            "Rejected Requirements",
            rejected_count,
        )

        col3.metric(
            "Uncertain Requirements",
            uncertain_count,
        )

        st.dataframe(
            [
                {
                    "Requirement ID": review.get(
                        "requirement_id"
                    ),

                    "Verdict": review.get(
                        "verdict"
                    ),

                    "Reason": review.get(
                        "reason"
                    ),

                    "Issue Count": len(
                        review.get(
                            "issues",
                            [],
                        )
                    ),
                }

                for review in reviews
            ],

            use_container_width=True,

            hide_index=True,
        )

        for review in reviews:

            requirement_id = review.get(
                "requirement_id",
                "Unknown",
            )

            verdict_value = review.get(
                "verdict",
                "unknown",
            )

            with st.expander(
                f"{requirement_id} - "
                f"{verdict_value.upper()}"
            ):

                if verdict_value == "accept":

                    st.success("ACCEPT")

                elif verdict_value == "reject":

                    st.error("REJECT")

                else:

                    st.warning("UNCERTAIN")

                st.markdown(
                    "**Review Reason**"
                )

                st.text(
                    review.get(
                        "reason",
                        "",
                    )
                )

                st.markdown(
                    "**Identified Issues**"
                )

                issues = review.get(
                    "issues",
                    [],
                )

                if issues:

                    for issue in issues:

                        st.error(issue)

                else:

                    st.text(
                        "No issues reported."
                    )

    else:

        st.info(
            "No completed semantic requirement reviews."
        )

    # --------------------------------------------------------
    # 10.10 Global governance issues
    # --------------------------------------------------------

    st.subheader(
        "Global Governance Issues"
    )

    global_issues = semantic.get(
        "global_issues"
    ) or []

    if global_issues:

        for issue in global_issues:

            st.error(issue)

    elif reviews:

        st.success(
            "No global issues reported by the reviewer."
        )

    else:

        st.info(
            "Global semantic review not completed."
        )

    # --------------------------------------------------------
    # 10.11 Unresolved architectural questions
    # --------------------------------------------------------

    st.subheader(
        "Unresolved Architectural Questions"
    )

    questions = plan.get(
        "unresolved_questions"
    ) or []

    if questions:

        st.warning(
            "Unresolved questions block Phase A approval."
        )

        for question in questions:

            with st.container(border=True):

                st.text(
                    "Requirement ID: "
                    + str(
                        question.get(
                            "requirement_id",
                            "Unknown",
                        )
                    )
                )

                st.text(
                    question.get(
                        "question",
                        "",
                    )
                )

    elif assignments:

        st.success(
            "No unresolved questions reported."
        )

    else:

        st.info(
            "Ownership planning not completed."
        )

    # --------------------------------------------------------
    # 10.12 Overall architecture governance
    # --------------------------------------------------------

    st.subheader(
        "Overall Architecture Governance"
    )

    st.json(governance)

    for error in governance.get(
        "errors",
        [],
    ):

        st.error(error)

    for warning in governance.get(
        "warnings",
        [],
    ):

        st.warning(warning)

    for limitation in governance.get(
        "limitations",
        [],
    ):

        st.caption(limitation)

    st.info(
        "Phase B architecture composition has not been "
        "implemented. No final architecture is published."
    )

    # --------------------------------------------------------
    # 10.13 Experimental evidence
    # --------------------------------------------------------

    st.subheader(
        "Experimental Evidence"
    )

    st.text(
        "Engine version: "
        + str(
            evidence.get(
                "engine_version",
                "not recorded",
            )
        )
    )

    st.text(
        "Generation model: "
        + str(
            evidence.get(
                "model",
                "not recorded",
            )
        )
    )

    st.text(
        "Temperature: "
        + str(
            evidence.get(
                "temperature",
                "not recorded",
            )
        )
    )

    st.text(
        "Experiment status: "
        + str(
            evidence.get(
                "status",
                "not recorded",
            )
        )
    )

    st.text(
        "Failure phase: "
        + str(
            evidence.get(
                "failure_phase"
            )
            or result.get(
                "e2_ui_failure_phase"
            )
            or "none"
        )
    )

    # --------------------------------------------------------
    # 10.14 Phase A generation attempt history
    # --------------------------------------------------------

    generation_attempts = evidence.get(
        "attempts"
    ) or []

    st.subheader(
        "Phase A Generation Attempt History"
    )

    if generation_attempts:

        st.dataframe(
            [
                {
                    "Requirement ID": attempt.get(
                        "requirement_id"
                    ),

                    "Attempt": attempt.get(
                        "attempt"
                    ),

                    "Structural Validity": attempt.get(
                        "structural_valid"
                    ),

                    "Status": attempt.get(
                        "status"
                    ),

                    "Duration (s)": attempt.get(
                        "duration_seconds"
                    ),

                    "Error": attempt.get(
                        "error"
                    ),
                }

                for attempt in generation_attempts
            ],

            use_container_width=True,

            hide_index=True,
        )

        for index, attempt in enumerate(
            generation_attempts,
            start=1,
        ):

            requirement_id = attempt.get(
                "requirement_id",
                "Unknown",
            )

            attempt_number = attempt.get(
                "attempt",
                index,
            )

            with st.expander(
                f"Generation: {requirement_id} "
                f"- Attempt {attempt_number}"
            ):

                st.markdown(
                    "**Prompt**"
                )

                st.code(
                    str(
                        attempt.get("prompt")
                        or ""
                    ),

                    language="text",
                )

                st.markdown(
                    "**Raw LLM Response**"
                )

                st.code(
                    str(
                        attempt.get("raw_response")
                        or ""
                    ),

                    language="json",
                )

                st.markdown(
                    "**Parsed Candidate**"
                )

                st.json(
                    attempt.get(
                        "parsed_candidate"
                    )
                )

                st.markdown(
                    "**Execution Diagnostics**"
                )

                st.json(
                    {
                        "status": attempt.get(
                            "status"
                        ),

                        "structural_valid": attempt.get(
                            "structural_valid"
                        ),

                        "semantic_approval": attempt.get(
                            "semantic_approval"
                        ),

                        "duration_seconds": attempt.get(
                            "duration_seconds"
                        ),

                        "error": attempt.get(
                            "error"
                        ),
                    }
                )

    else:

        st.info(
            "No generation attempts recorded."
        )

    # --------------------------------------------------------
    # 10.15 Semantic governance attempt history
    # --------------------------------------------------------

    st.subheader(
        "Semantic Governance Attempt History"
    )

    governance_attempts = governance_evidence.get(
        "attempts"
    ) or []

    if governance_attempts:

        for index, attempt in enumerate(
            governance_attempts,
            start=1,
        ):

            attempt_number = attempt.get(
                "attempt",
                index,
            )

            with st.expander(
                f"Governance Attempt {attempt_number}"
            ):

                st.markdown(
                    "**Independent Reviewer Prompt**"
                )

                st.code(
                    str(
                        attempt.get("prompt")
                        or ""
                    ),

                    language="text",
                )

                st.markdown(
                    "**Raw Reviewer Response**"
                )

                st.code(
                    str(
                        attempt.get("raw_response")
                        or ""
                    ),

                    language="json",
                )

                st.markdown(
                    "**Parsed Semantic Review**"
                )

                st.json(
                    attempt.get(
                        "parsed_review"
                    )
                )

                if attempt.get("error"):

                    st.error(
                        attempt["error"]
                    )

    else:

        st.info(
            "No semantic governance attempts recorded."
        )

    # --------------------------------------------------------
    # 10.16 Complete structured artifacts
    # --------------------------------------------------------

    st.subheader(
        "Complete Structured Artifacts"
    )

    with st.expander(
        "Canonical E1 Requirement Model"
    ):

        st.json(
            result.get(
                "requirement_model_structured"
            )
            or {}
        )

    with st.expander(
        "Complete Ownership Plan"
    ):

        st.json(plan)

    with st.expander(
        "Complete Structural Validation"
    ):

        st.json(structural)

    with st.expander(
        "Complete Semantic Review"
    ):

        st.json(semantic)

    with st.expander(
        "Complete Architecture Governance"
    ):

        st.json(governance)

    with st.expander(
        "Complete Experimental Evidence"
    ):

        st.json(evidence)

    with st.expander(
        "Human-readable Architecture Output"
    ):

        st.code(
            str(
                result.get("architecture")
                or ""
            ),

            language="json",
        )

    with st.expander(
        "Execution Logs"
    ):

        st.text(
            "\n".join(
                str(log)

                for log in result.get(
                    "logs",
                    [],
                )
            )
        )

    with st.expander(
        "Complete E2 State"
    ):

        st.json(result)

    # --------------------------------------------------------
    # 10.17 Export experimental results
    # --------------------------------------------------------

    st.subheader(
        "Export Engine 2 Results"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            "Download E2 Phase A Output JSON",

            data=json.dumps(
                result,

                ensure_ascii=False,

                indent=2,
            ),

            file_name="e2_phase_a_output.json",

            mime="application/json",

            key="download_e2_output",
        )

    with col2:

        st.download_button(
            "Download E2 Experimental Evidence JSON",

            data=json.dumps(
                {
                    **evidence,

                    "e2_result": result,
                },

                ensure_ascii=False,

                indent=2,
            ),

            file_name="e2_experimental_evidence.json",

            mime="application/json",

            key="download_e2_evidence",
        )

    st.caption(
        "Experimental exports include rejected and failed "
        "runs for research evaluation. They are not approved "
        "inputs for Engine 3."
    )


# ============================================================
# 11. SESSION STATE INITIALIZATION
# ============================================================

st.session_state.setdefault(
    "e1_test_result",
    None,
)

st.session_state.setdefault(
    "phase1_pipeline",
    {},
)

st.session_state.setdefault(
    "e2_test_result",
    None,
)

st.session_state.setdefault(
    "e2_input_validation",
    None,
)


# ============================================================
# 12. ENGINE SELECTION
# ============================================================

mode = st.sidebar.selectbox(
    "Execution mode",

    [
        "Full pipeline",
        "Engine 1 Only",
        "Engine 2 Only",
    ],

    key="execution_mode",
)


# ============================================================
# 13. ENGINE 1 INDEPENDENT EXECUTION
# ============================================================

if mode == "Engine 1 Only":

    st.title(
        "Engine 1 Only"
    )

    st.caption(
        "Controlled canonical requirement analysis. "
        "No downstream execution."
    )

    with st.form("e1_test_form"):

        requirement = st.text_area(
            "Software requirement",

            key="e1_requirement_input",
        )

        submitted = st.form_submit_button(
            "Analyze requirement"
        )

    if submitted:

        st.session_state[
            "e1_test_result"
        ] = None

        if not requirement.strip():

            st.error(
                "Enter a software requirement."
            )

        else:

            fresh: AgentState = {
                "requirement": requirement,

                "requirement_analysis_mode": "canonical_v1",

                "logs": [],
            }

            try:

                with st.spinner(
                    "Analyzing requirements"
                ):

                    update = analyze_requirement(
                        fresh
                    )

                st.session_state[
                    "e1_test_result"
                ] = {
                    **fresh,
                    **update,
                }

            except Exception as error:

                st.session_state[
                    "e1_test_result"
                ] = {
                    **fresh,

                    "analysis_structured": {},

                    "requirement_governance": {
                        "valid": False,
                    },

                    "requirement_analysis_failure_phase":
                        "ui_invocation",

                    "e1_ui_error": str(error),
                }

    if st.session_state[
        "e1_test_result"
    ] is not None:

        e1_result = st.session_state[
            "e1_test_result"
        ]

        render_e1_result(
            e1_result
        )

        st.download_button(
            "Download E1 Output JSON",

            data=json.dumps(
                e1_result,

                ensure_ascii=False,

                indent=2,
            ),

            file_name="e1_output.json",

            mime="application/json",

            disabled=(
                e1_result.get(
                    "requirement_governance",
                    {},
                ).get("valid")
                is not True
            ),

            key="download_e1_output",
        )


# ============================================================
# 14. ENGINE 2 INDEPENDENT EXECUTION
# ============================================================

elif mode == "Engine 2 Only":

    st.title(
        "Engine 2 Only"
    )

    st.caption(
        "Independent Phase A responsibility ownership "
        "planning and governance."
    )

    st.info(
        "Provide the complete approved Engine 1 output JSON. "
        "Engine 1 will not be executed again. Phase B and "
        "Engines 3-8 will not be invoked."
    )

    # --------------------------------------------------------
    # 14.1 E1 JSON input form
    # --------------------------------------------------------

    with st.form("e2_test_form"):

        exported = st.text_area(
            "Engine 1 Output JSON",

            key="e2_e1_json_input",

            height=350,

            placeholder=(
                "Paste the complete approved "
                "Engine 1 output JSON here."
            ),
        )

        submitted = st.form_submit_button(
            "Run Engine 2"
        )

    # --------------------------------------------------------
    # 14.2 Execute Engine 2
    # --------------------------------------------------------

    if submitted:

        # Clear previous experimental results.

        st.session_state[
            "e2_test_result"
        ] = None

        st.session_state[
            "e2_input_validation"
        ] = None

        # ----------------------------------------------------
        # Step 1: Validate approved E1 output
        # ----------------------------------------------------

        with st.spinner(
            "Validating approved Engine 1 output..."
        ):

            checked = validate_e2_input(
                exported
            )

        st.session_state[
            "e2_input_validation"
        ] = {
            key: value

            for key, value in checked.items()

            if key != "state"
        }

        # ----------------------------------------------------
        # Step 2: Continue only with approved E1 input
        # ----------------------------------------------------

        if checked["valid"]:

            e2_state = checked["state"]

            execution_phase = "phase_a_generation"

            # Remove stale UI-specific diagnostics.

            e2_state.pop(
                "e2_ui_error",
                None,
            )

            e2_state.pop(
                "e2_ui_failure_phase",
                None,
            )

            try:

                # Import E2 modules only when E2 is executed.

                from agent.nodes.architect import (
                    reason_architecture,
                )

                from agent.nodes.architecture_governance import (
                    govern_architecture_ownership,
                )

                # --------------------------------------------
                # Step 3: Phase A ownership generation
                # --------------------------------------------

                with st.spinner(
                    "Phase A: Generating responsibility "
                    "ownership proposals..."
                ):

                    e2_state = reason_architecture(
                        e2_state
                    )

                # Preserve generation results before
                # invoking independent governance.

                st.session_state[
                    "e2_test_result"
                ] = e2_state

                planning = e2_state.get(
                    "architecture_ownership_planning"
                ) or {}

                # --------------------------------------------
                # Step 4: Independent Phase A governance
                # --------------------------------------------

                if (
                    planning.get("status")
                    == "pending_governance"
                ):

                    execution_phase = (
                        "phase_a_governance"
                    )

                    with st.spinner(
                        "Phase A: Executing independent "
                        "structural and semantic governance..."
                    ):

                        e2_state = (
                            govern_architecture_ownership(
                                e2_state
                            )
                        )

                # --------------------------------------------
                # Step 5: Preserve final experimental state
                # --------------------------------------------

                st.session_state[
                    "e2_test_result"
                ] = e2_state

            except Exception as error:

                message = str(error)

                # Preserve available artifacts when an
                # unexpected invocation error occurs.

                planning = e2_state.get(
                    "architecture_ownership_planning"
                ) or {}

                failure_status = (
                    "governance_failed"

                    if execution_phase
                    == "phase_a_governance"

                    else "failed"
                )

                planning.update(
                    {
                        "enabled": True,

                        "approved": False,

                        "status": failure_status,
                    }
                )

                planning["errors"] = [
                    *planning.get(
                        "errors",
                        [],
                    ),

                    message,
                ]

                # Revoke any incomplete approval flags.

                failed_plan = planning.get(
                    "plan"
                )

                if isinstance(
                    failed_plan,
                    dict,
                ):

                    failed_plan["approved"] = False

                    failed_plan[
                        "semantic_approval"
                    ] = False

                    failed_plan[
                        "status"
                    ] = failure_status

                semantic = planning.get(
                    "semantic_review"
                )

                if isinstance(
                    semantic,
                    dict,
                ):

                    semantic[
                        "semantic_approval"
                    ] = False

                    semantic[
                        "review_required"
                    ] = True

                    semantic[
                        "status"
                    ] = "failed"

                e2_state[
                    "architecture_ownership_planning"
                ] = planning

                e2_state[
                    "architecture_governance"
                ] = {
                    "valid": False,

                    "approved": False,

                    "status": "failed",

                    "errors": [
                        message,
                    ],

                    "warnings": [],

                    "limitations": [
                        "Engine 2 invocation did not complete."
                    ],
                }

                # Prevent incomplete architecture publication.

                for key in (
                    "architecture_structured",

                    "approved_architecture_structured",

                    "candidate_architecture_structured",
                ):

                    e2_state[key] = {}

                # Preserve UI invocation diagnostics.

                e2_state[
                    "e2_ui_error"
                ] = message

                e2_state[
                    "e2_ui_failure_phase"
                ] = execution_phase

                e2_state[
                    "architecture"
                ] = (
                    f"Engine 2 invocation failed "
                    f"during {execution_phase}: "
                    f"{message}"
                )

                evidence = e2_state.get(
                    "architecture_experiment_evidence"
                )

                if not isinstance(
                    evidence,
                    dict,
                ):

                    evidence = {}

                evidence["status"] = (
                    "ui_invocation_failed"
                )

                evidence["failure_phase"] = (
                    execution_phase
                )

                evidence["ui_error"] = message

                e2_state[
                    "architecture_experiment_evidence"
                ] = evidence

                e2_state.setdefault(
                    "logs",
                    [],
                ).append(
                    f"[E2 UI] {execution_phase}: {message}"
                )

                st.session_state[
                    "e2_test_result"
                ] = e2_state

    # --------------------------------------------------------
    # 14.3 Display E1 input validation
    # --------------------------------------------------------

    input_validation = st.session_state[
        "e2_input_validation"
    ]

    if input_validation is not None:

        st.subheader(
            "E1 Input Validation"
        )

        if input_validation.get(
            "valid"
        ) is True:

            st.success(
                "Approved Engine 1 output accepted "
                "by Engine 2."
            )

            requirement_count = (
                input_validation.get(
                    "checks",
                    {},
                ).get(
                    "requirement_count",
                    "unknown",
                )
            )

            st.text(
                "Canonical requirements received: "
                + str(requirement_count)
            )

        else:

            st.error(
                "E1 input rejected. "
                "Engine 2 was not invoked."
            )

            for error in input_validation.get(
                "errors",
                [],
            ):

                st.error(error)

        with st.expander(
            "Input Validation Details",

            expanded=not input_validation.get(
                "valid"
            ),
        ):

            st.json(
                input_validation
            )

    # --------------------------------------------------------
    # 14.4 Display E2 experimental results
    # --------------------------------------------------------

    e2_result = st.session_state[
        "e2_test_result"
    ]

    if e2_result is not None:

        if e2_result.get(
            "e2_ui_error"
        ):

            st.error(
                "Engine 2 invocation failed."
            )

            st.text(
                e2_result[
                    "e2_ui_error"
                ]
            )

            st.caption(
                "Failure phase: "
                + str(
                    e2_result.get(
                        "e2_ui_failure_phase"
                    )
                )
            )

        render_e2_result(
            e2_result
        )


# ============================================================
# 15. FULL PIPELINE EXECUTION
# ============================================================

else:

    st.title(
        "Software generation"
    )

    with st.form("pipeline_form"):

        requirement = st.text_area(
            "Software requirement",

            key="pipeline_requirement_input",
        )

        submitted = st.form_submit_button(
            "Generate Project"
        )

    if submitted:

        st.session_state[
            "phase1_pipeline"
        ] = {}

        if not requirement.strip():

            st.error(
                "Enter a software requirement."
            )

        else:

            fresh: AgentState = {
                "requirement": requirement,

                "requirement_analysis_mode": "legacy",

                "logs": [],
            }

            st.session_state[
                "phase1_pipeline"
            ] = dict(fresh)

            try:

                with st.spinner(
                    "Running generation pipeline"
                ):

                    for update in get_graph().stream(
                        fresh,

                        stream_mode="updates",
                    ):

                        for value in update.values():

                            if isinstance(
                                value,
                                dict,
                            ):

                                st.session_state[
                                    "phase1_pipeline"
                                ].update(value)

            except Exception as error:

                st.error(
                    "Pipeline execution failed."
                )

                st.text(
                    str(error)
                )

    pipeline = st.session_state[
        "phase1_pipeline"
    ]

    if pipeline:

        evaluation = pipeline.get(
            "evaluation_structured"
        ) or {}

        if evaluation.get(
            "final_accepted"
        ) is True:

            st.success(
                "Project accepted"
            )

        elif evaluation.get(
            "final_accepted"
        ) is False:

            st.error(
                "Project not accepted"
            )

        else:

            st.info(
                "Final pipeline acceptance: not evaluated."
            )

        st.json(pipeline)