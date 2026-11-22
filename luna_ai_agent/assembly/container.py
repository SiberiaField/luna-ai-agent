from dataclasses import dataclass

from luna_ai_agent.core.config import Settings
from luna_ai_agent.application.use_cases import ChatUseCase
from luna_ai_agent.agent.main_agent.factory import build_main_agent


@dataclass
class ApplicationContainer:
    chat_use_case: ChatUseCase


def build_container(settings: Settings):
    agent = build_main_agent(settings)
    return ApplicationContainer(
        chat_use_case=ChatUseCase(agent)
    )
