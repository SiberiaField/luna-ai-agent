from pydantic import BaseModel


class RAGLLMSettings(BaseModel):
    base_url: str = "https://api.openai.com/v1"
    api_key: str | None = None
    model_name: str = "gpt-4o-mini"
