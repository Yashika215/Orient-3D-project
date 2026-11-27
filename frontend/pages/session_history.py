"""Session history page entry point."""


def render(api: dict) -> None:
    api["session_history"]()
