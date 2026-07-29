"""Agentic automatic feature discovery.

Layout:
    contracts.py   shared dataclasses; the only vocabulary agents exchange
    dsl.py         the restricted feature expression language + compiler
    data/          schema inference, IEEE-CIS loader, planted-signal oracle
    validate/      static AST checks, sandboxed execution, leakage detection
    evaluation/    splitting protocol and the noise-calibrated scorer
    memory/        append-only store, dedup, anti-collapse summarisation
    agents/        planner, critic
    orchestrator.py the loop that spends the budget
"""

__version__ = "0.2.0"
