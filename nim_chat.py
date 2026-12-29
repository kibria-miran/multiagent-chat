"""
Two NIM models having a conversation via AutoGen.

Agent 1: nvidia/nemotron-3.5-bolt-e4b       — plays the role of a curious scientist
Agent 2: nvidia/nemotron-3.5-lightning-30b-a3b — plays the role of a skeptical philosopher

They debate: "Is artificial intelligence truly intelligent, or just pattern matching?"
The conversation runs for 6 messages (3 rounds each) then stops.
"""

import asyncio
import os
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.models import ModelInfo, ModelFamily

NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
NIM_API_KEY = os.environ.get("NIM_API_KEY")

# ModelInfo is required for non-OpenAI models
_nim_model_info = ModelInfo(
    vision=False,
    function_calling=False,
    json_output=False,
    structured_output=False,
    family=ModelFamily.UNKNOWN,
)


def nim_client(model: str) -> OpenAIChatCompletionClient:
    if not NIM_API_KEY:
        raise RuntimeError("NIM_API_KEY environment variable is not set.")
    return OpenAIChatCompletionClient(
        model=model,
        base_url=NIM_BASE_URL,
        api_key=NIM_API_KEY,
        model_info=_nim_model_info,
    )


async def main() -> None:
    scientist_client = nim_client("nvidia/nemotron-3.5-bolt-e4b")
    scientist = AssistantAgent(
        name="Scientist",
        model_client=scientist_client,
        system_message=(
            "You are a curious and enthusiastic scientist. "
            "You believe AI exhibits genuine intelligence through emergent behaviour. "
            "Engage in a thoughtful debate. Keep each reply to 3-4 sentences."
        ),
    )

    philosopher_client = nim_client("nvidia/nemotron-3.5-lightning-30b-a3b")
    philosopher = AssistantAgent(
        name="Philosopher",
        model_client=philosopher_client,
        system_message=(
            "You are a sharp, skeptical philosopher. "
            "You argue that AI is sophisticated pattern matching, not true intelligence. "
            "Challenge the scientist's points directly. Keep each reply to 3-4 sentences."
        ),
    )

    # Stop after 6 messages (3 rounds each)
    termination = MaxMessageTermination(max_messages=6)

    team = RoundRobinGroupChat(
        participants=[scientist, philosopher],
        termination_condition=termination,
    )

    # Kick off with a topic
    await Console(
        team.run_stream(
            task="Is artificial intelligence truly intelligent, or just pattern matching? Begin the debate."
        )
    )

    await scientist_client.close()
    await philosopher_client.close()


if __name__ == "__main__":
    asyncio.run(main())
