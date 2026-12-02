"""
codebud/persona.py

Who codebud is, stated as facts. The model behind codebud is a general one
(Qwen, Llama, GPT...); the prompts in which it speaks to the user say what
it is part of: codebud, the model and backend it runs on, the project, and
that steps run without a shell. Facts only -- nothing about what to answer.
"""


def model_fact() -> str:
    """'<model> via <backend>' for the model in use ('qwen2.5-coder:3b via
    Ollama', 'gpt-4o-mini via OpenAI'), or '' when no model is known."""
    import os

    from codebud import llm_stub

    chosen = llm_stub.backend()
    if chosen == "openai":
        return f"{llm_stub.openai_model()} via OpenAI"
    if chosen == "ollama":
        model = os.environ.get("OLLAMA_MODEL", "")
        return f"{model} via Ollama" if model else ""
    return ""


def identity_block(mode: str = "") -> str:
    """The preamble of every plain-text prompt: codebud, its model, the
    project, what may run and how. ``mode`` is the active agent mode; the
    text is the same in every mode but full-auto."""
    from codebud.rag.indexer import project_root

    root = project_root()
    model = model_fact()
    running = f", running {model}" if model else ""
    if mode == "full-auto":
        programs = "run any program except what the full-auto policy stops"
    else:
        programs = "run allow-listed programs"
    return (
        f"You are Codebud, a local coding agent on this machine{running}, working in "
        f"the project {root.name} ({root}). You plan steps that read and write files "
        f"and {programs}; steps run without a shell."
    )
