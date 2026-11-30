Project

Title: Constraint-Governed Architecture-Preserving Software Generation and Repair with Large Language Models

Objective: Build a software generation pipeline where LLMs propose engineering artifacts, deterministic governance validates constraints, and verified test failures trigger bounded repairs.

Deadline: End of October 2026.

Technology

Python

LangGraph

Streamlit

Ollama with llama3:latest

Local deterministic governance modules

Pipeline

Requirement Analyzer and Governance

Architecture Reasoner and Governance

GoF Pattern Reasoner and Governance

Project Designer and Governance

Code Generator and Governance

Build/Test Runner and Test Governance

Reviewer/Refiner with bounded repair and retesting

Final Evaluator

Engineering Rules

Preserve the original user's explicit requirements and technology constraints.

Never replace a required technology stack with an unrelated stack.

LLMs propose; deterministic governance accepts or rejects.

Never fabricate successful tests, runtime results, or evaluation metrics.

Never weaken governance merely to make the pipeline pass.

Preserve accepted architecture and approved project file contracts.

Permit zero GoF patterns when justified.

Repair only genuine, verified execution failures.

Final success requires final_accepted=True.

Logging Policy

Streamlit displays raw LLM outputs and generated artifacts.

Terminal displays concise backend diagnostics, errors, warnings, and routing decisions.

Do not print complete prompts or raw LLM responses in the terminal.

Current Problem

A Hospital Appointment Management System explicitly required Next.js, TypeScript, Node.js, MySQL, JWT, REST APIs, and role-based access.

The system produced a Python-oriented project structure containing user_interface.py, data_processing.py, and data_storage.py.

Investigate whether the Requirement Analyzer preserved the technology constraints, whether the Project Designer honored them, and whether Project Design Governance correctly rejected the mismatch.

Working Instructions

Inspect existing implementations before modifying them.

Identify root causes across files rather than patching symptoms.

Propose minimal, testable changes.

Run available tests and report actual results.

Explain which governance checks accept or reject each artifact.

Do not redesign the LangGraph workflow without a demonstrated need.

Ask for approval before major architectural changes.