import typer

from luna_ai_agent.core.config.settings import Settings


settings = Settings()
app = typer.Typer()


@app.command()
def build():
    """
    Use this command to build agent knowledge graph from documents.
    """
    # TODO: write cli command for knowledge graph building
