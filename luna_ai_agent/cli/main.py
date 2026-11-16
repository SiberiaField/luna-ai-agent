import typer

from luna_ai_agent.cli.chat import app as chat_app


app = typer.Typer()
app.add_typer(chat_app)


if __name__ == "__main__":
    app()
