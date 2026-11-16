from typing import TypedDict


class ChatInput(TypedDict):
    content: str
    user_id: str
    session_id: str


class ChatResult(TypedDict):
    answer: str
    session_id: str
