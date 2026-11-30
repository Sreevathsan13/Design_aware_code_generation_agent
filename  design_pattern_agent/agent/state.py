
"""
Agent State
===========

Shared state contract for the LangGraph software generation pipeline.

Pipeline:
    Requirement Analyzer
        -> Requirement Governance
        -> Architecture Reasoner
        -> GoF Pattern Reasoner
        -> Project Designer
        -> Code Generator
        -> Build/Test Runner
        -> Reviewer/Repair

LangGraph manages execution and routing.

LLMs propose engineering artifacts.
Local governance components validate those artifacts.

The state stores both human-readable outputs and structured
machine-consumable results.

All fields are optional at initialization because they are
populated progressively by the graph nodes.
"""

from typing import TypedDict, List


class AgentState(TypedDict, total=False):

    # =========================================================
    # 1. ORIGINAL USER REQUIREMENT
    # =========================================================

    # Original natural-language software requirement.
    #
    # This is the authoritative source for requested features,
    # restrictions, and explicitly specified technologies.
    requirement: str

    # =========================================================
    # 2. REQUIREMENT ANALYSIS
    # =========================================================

    # Raw response from the Requirement Analyzer LLM.
    analysis: str

    # Opt-in E1 canonical artifacts. Canonical approval is not pipeline acceptance.
    requirement_analysis_mode: str
    requirement_analysis_mode_used: str
    candidate_requirement_extraction: dict | None
    requirement_source_inventory: list[dict]
    requirement_evidence_resolution: dict
    candidate_requirement_model: dict | None
    requirement_model_structured: dict | None
    universal_requirement_governance: dict
    requirement_legacy_projection: dict
    requirement_analysis_attempts: list[dict]
    requirement_analysis_failure_phase: str | None

    # Candidate structured requirement model.
    #
    # This is NOT authoritative until local validation passes.
    #
    # Retained for debugging, research evaluation, and
    # diagnosing rejected LLM responses.
    candidate_analysis_structured: dict

    # Local requirement governance result.
    #
    # Expected structure:
    #
    # {
    #     "valid": True,
    #     "errors": [],
    #     "warnings": [],
    #     "traceability": [],
    #     "limitations": []
    # }
    #
    # This verdict is produced by local Python code.
    requirement_governance: dict

    # Accepted structured requirement model.
    #
    # If governance rejects the candidate, this should
    # remain empty.
    #
    # Expected structure:
    #
    # {
    #     "functional_reqs": [],
    #
    #     "actors": [
    #         {
    #             "name": "",
    #             "capabilities": []
    #         }
    #     ],
    #
    #     "entities": [
    #         {
    #             "name": "",
    #             "responsibility": "",
    #             "attributes": [],
    #             "behaviors": []
    #         }
    #     ],
    #
    #     "business_rules": [
    #         {
    #             "rule": "",
    #             "source": "explicit | implied"
    #         }
    #     ],
    #
    #     "responsibilities": [
    #         {
    #             "area": "",
    #             "responsibility": ""
    #         }
    #     ],
    #
    #     "constraints": [
    #         {
    #             "constraint": "",
    #             "source": "explicit | implied"
    #         }
    #     ],
    #
    #     "technical_challenges": [
    #         {
    #             "area": "",
    #             "challenge": "",
    #             "reason": ""
    #         }
    #     ],
    #
    #     "quality_requirements": [
    #         {
    #             "quality": "Exact quality obligation",
    #             "reason": None  # or a supplied non-empty string
    #         }
    #     ],
    #
    #     "uncertainties": [],
    #
    #     "validation": {
    #         "valid": True,
    #         "errors": [],
    #         "warnings": []
    #     }
    # }
    analysis_structured: dict

    # =========================================================
    # 3. ARCHITECTURE REASONING
    # =========================================================

    # Raw architecture response from the LLM.
    architecture: str

    # Structured architecture model.
    #
    # Architecture describes conceptual responsibilities,
    # components, interactions, and dependencies.
    #
    # It does not define physical source files.
    #
    # Expected structure:
    #
    # {
    #     "style": {
    #         "name": "",
    #         "reason": ""
    #     },
    #
    #     "responsibility_areas": [
    #         {
    #             "name": "",
    #             "responsibility": "",
    #             "reason": ""
    #         }
    #     ],
    #
    #     "components": [
    #         {
    #             "name": "",
    #             "responsibility": "",
    #             "responsibility_area": "",
    #             "dependencies": [],
    #             "requirement_basis": ""
    #         }
    #     ],
    #
    #     "interactions": [
    #         {
    #             "from": "",
    #             "to": "",
    #             "type": "",
    #             "purpose": ""
    #         }
    #     ],
    #
    #     "dependency_rules": [],
    #     "data_management": [],
    #     "validation_and_error_handling": [],
    #     "security": [],
    #     "consistency_and_concurrency": [],
    #     "external_integrations": [],
    #     "quality_considerations": [],
    #     "architectural_decisions": [],
    #     "unresolved_decisions": [],
    #
    #     "validation": {
    #         "valid": True,
    #         "errors": [],
    #         "warnings": []
    #     }
    # }
    architecture_structured: dict
    approved_architecture_structured: dict
    candidate_architecture_structured: dict
    architecture_governance: dict
    architecture_attempt_count: int
    # Experimental E2 reasoning artifact; never an architecture approval.
    architecture_ownership_planning: dict
    architecture_experiment_evidence: dict
    architecture_generation_llm_calls: int

    # =========================================================
    # 4. DESIGN PATTERN REASONING
    # =========================================================

    # Human-readable summary of selected GoF patterns.
    #
    # Zero patterns is a valid decision.
    selected_pattern: str

    # Structured GoF pattern decisions.
    #
    # Expected structure:
    #
    # {
    #     "patterns": [
    #         {
    #             "name": "",
    #             "application_area": "",
    #             "problem": "",
    #             "evidence": [],
    #             "why_it_fits": "",
    #             "why_plain_design_is_insufficient": "",
    #
    #             "participants": [
    #                 {
    #                     "gof_role": "",
    #                     "application_participant": "",
    #                     "responsibility": ""
    #                 }
    #             ],
    #
    #             "integration": "",
    #             "benefits": [],
    #             "tradeoffs": []
    #         }
    #     ],
    #
    #     "rejected_candidates": [],
    #     "overall_reason": "",
    #     "no_pattern_reason": "",
    #
    #     "validation": {
    #         "valid": True,
    #         "errors": [],
    #         "warnings": []
    #     }
    # }
    pattern_details: dict

    # =========================================================
    # 5. PROJECT DESIGN
    # =========================================================

    # Raw project design response.
    project_design: str

    # Structured project design.
    #
    # Converts requirements, architecture, and approved
    # patterns into a concrete project structure.
    #
    # Expected structure:
    #
    # {
    #     "project_name": "",
    #
    #     "technology": {
    #         "languages": [],
    #         "frameworks": [],
    #         "databases": [],
    #         "build_tools": [],
    #         "test_tools": [],
    #         "other": []
    #     },
    #
    #     "technology_reasoning": "",
    #
    #     "files": [
    #         {
    #             "path": "",
    #             "purpose": ""
    #         }
    #     ],
    #
    #     "pattern_mapping": [
    #         {
    #             "pattern": "",
    #             "application_area": "",
    #             "files": [],
    #             "reason": ""
    #         }
    #     ],
    #
    #     "design_notes": [],
    #
    #     "build": {
    #         "tool": "",
    #         "command": ""
    #     },
    #
    #     "test": {
    #         "tool": "",
    #         "command": ""
    #     }
    # }
    project_design_structured: dict

    # Deterministic project design validation.
    #
    # Expected structure:
    #
    # {
    #     "valid": True,
    #     "errors": [],
    #     "warnings": [],
    #     "file_count": 0,
    #     "source_file_count": 0,
    #     "test_file_count": 0,
    #     "duplicate_paths": [],
    #     "unsafe_paths": []
    # }
    project_design_validation: dict

    # =========================================================
    # 6. CODE GENERATION
    # =========================================================

    # Human-readable combined generated source.
    generated_code: str

    # Actual generated project files.
    #
    # Keys are project-relative file paths.
    # Values are complete file contents.
    #
    # Example:
    #
    # {
    #     "main.py": "...",
    #     "requirements.txt": "...",
    #     "tests/test_main.py": "..."
    # }
    #
    # Other programming languages and stacks are supported.
    generated_files: dict

    # Explanation of generated implementation.
    code_explanation: str

    # Generation diagnostics.
    #
    # Expected structure:
    #
    # {
    #     "files": {},
    #     "errors": [],
    #     "warnings": [],
    #     "expected_files": [],
    #     "generated_files": [],
    #     "missing_files": [],
    #     "complete": False
    # }
    generation_diagnostics: dict

    # =========================================================
    # 7. BUILD AND TEST EXECUTION
    # =========================================================

    # Human-readable build/test results.
    test_results: str

    # Structured results of actual local execution.
    #
    # Expected structure:
    #
    # {
    #     "status":
    #         "passed | failed | blocked | unknown",
    #
    #     "runtime_executed": True,
    #
    #     "technology": {
    #         "languages": [],
    #         "frameworks": [],
    #         "build_tools": [],
    #         "test_tools": []
    #     },
    #
    #     "build": {
    #         "attempted": True,
    #         "command": "",
    #         "exit_code": 0,
    #         "stdout": "",
    #         "stderr": "",
    #         "status": "passed"
    #     },
    #
    #     "tests": {
    #         "attempted": True,
    #         "command": "",
    #         "exit_code": 0,
    #         "stdout": "",
    #         "stderr": "",
    #         "status": "passed"
    #     },
    #
    #     "errors": [],
    #     "warnings": [],
    #     "failed_files": [],
    #     "checks": []
    # }
    test_details: dict

    # =========================================================
    # 8. REVIEW AND REFINEMENT
    # =========================================================

    # Human-readable review summary.
    review: str

    # Structured Reviewer result.
    #
    # Expected structure:
    #
    # {
    #     "status":
    #         "passed | refined | failed | unresolved",
    #
    #     "diagnosis": "",
    #
    #     "suggested_repair_targets": [],
    #     "files_refined": 0,
    #     "files_created": 0,
    #     "refined_files": [],
    #     "created_files": [],
    #     "rejected_attempts": [],
    #     "remaining_issues": [],
    #     "original_test_status": "",
    #     "original_test_errors": [],
    #     "requires_retest": False,
    #     "upstream_contracts_valid": True
    # }
    review_structured: dict

    # =========================================================
    # 9. THESIS EVALUATION
    # =========================================================

    # Human-readable research evaluation.
    evaluation: str

    # Machine-readable experimental metrics.
    #
    # To be defined in the evaluation phase.
    evaluation_structured: dict

    # =========================================================
    # 10. WORKFLOW METADATA
    # =========================================================

    # Execution events accumulated across graph nodes.
    logs: List[str]

    # Most recently executed pipeline stage.
    current_step: str

    # Number of repair/refinement cycles started.
    #
    # Controlled by graph.py to prevent infinite loops.
    refinement_attempts: int
