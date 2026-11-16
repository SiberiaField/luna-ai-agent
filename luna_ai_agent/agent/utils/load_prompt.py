from importlib.resources import files


def load_prompt(prompt_name: str) -> str:
    prompt_file = (
        files("luna_ai_agent.agent")
        .joinpath("prompts")
        .joinpath(prompt_name)
    )

    return prompt_file.read_text(encoding="utf-8")
