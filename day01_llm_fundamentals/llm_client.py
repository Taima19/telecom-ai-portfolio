
import os
import logging
from dataclasses import dataclass
from dotenv import load_dotenv ,find_dotenv
import anthropic

load_dotenv(find_dotenv())
log = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    content: str
    model: str
    input_tokens: int
    output_tokens: int
    total_tokens: int

    def print_summary(self):
        print(f"\n{'='*60}")
        print(f"Model : {self.model}")
        print(f"Tokens: {self.input_tokens} in / {self.output_tokens} out / {self.total_tokens} total")
        print(f"{'='*60}")
        print(self.content)
        print(f"{'='*60}\n")


def call_llm(
    user_message: str,
    system_message: str = "You are a helpful AI assistant.",
    model: str = "claude-haiku-4-5-20251001",
    temperature: float = 0.3,
    max_tokens: int = 500,
) -> LLMResponse:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY not found. Add it to your .env file."
        )

    client = anthropic.Anthropic(api_key=api_key)

    log.info(f"Calling {model} | temp={temperature} | max_tokens={max_tokens}")

    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        system=system_message,
        messages=[
            {"role": "user", "content": user_message},
        ],
    )

    return LLMResponse(
        content=response.content[0].text,
        model=response.model,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        total_tokens=response.usage.input_tokens + response.usage.output_tokens,
    )
