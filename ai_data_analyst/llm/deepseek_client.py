import os
import time
from openai import OpenAI


def get_client():
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY not set. Please add it in the sidebar.")
    return OpenAI(api_key=api_key, base_url="https://api.deepseek.com")


def call_llm(messages: list, temperature: float = 0.7, retries: int = 3) -> str:
    """Call DeepSeek API with retry logic."""
    client = get_client()
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model="deepseek-chat",
                messages=messages,
                temperature=temperature,
                max_tokens=4096,
            )
            return response.choices[0].message.content
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise RuntimeError(f"LLM call failed after {retries} retries: {e}")
