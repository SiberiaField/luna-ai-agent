import typer

from luna_ai_agent.assembly.container import build_container
from luna_ai_agent.core.config.settings import Settings


settings = Settings()
app = typer.Typer()


@app.command()
def chat():
    """
    Use this command to chat with agent.

    Type "exit" to stop chatting.
    """
    container = build_container(settings)

    while True:
        content = typer.prompt("You")

        if content == "exit":
            break

        response = container.chat_use_case.execute({
            "content": content,
            "user_id": "1",
            "session_id": "1"
        })

        typer.echo(f"LuNA Agent: {response}")
