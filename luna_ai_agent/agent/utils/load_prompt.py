from importlib.resources import files


def load_prompt(agent_name: str, prompt_name: str) -> str:
    prompt_file = (
        files("luna_ai_agent.agent")
        .joinpath(agent_name)
        .joinpath("prompts")
        .joinpath(prompt_name)
    )

    return prompt_file.read_text(encoding="utf-8")
