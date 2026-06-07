"""Evaluation layer for the AI Daily Evaluation Agent."""

__all__ = ["EvaluationRunner"]


def __getattr__(name: str):
    if name == "EvaluationRunner":
        from evaluation.runner import EvaluationRunner

        return EvaluationRunner
    raise AttributeError(name)
