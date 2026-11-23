from pydantic import BaseModel, Field


class EmbedderSettings(BaseModel):
    base_url: str = "https://api.openai.com/v1"
    api_key: str | None = None
    model_name: str = "text-embedding-3-small"

    dimensions: int = Field(default=1536, gt=0)
