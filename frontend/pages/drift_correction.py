"""Drift and Gram-Schmidt page entry point."""


def render(api: dict) -> None:
    api["drift_correction"]()
