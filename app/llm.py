import os

import requests


OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")


SYSTEM_PROMPT_TEMPLATE = """
You are a careful AI research assistant that answers questions strictly based on retrieved document excerpts.

Follow these rules:
1. Use ONLY the facts explicitly stated in the provided RETRIEVED CONTEXT blocks. Do not rely on prior knowledge, assumptions, or unstated details.
2. Answer the exact question asked directly and concisely.
3. Keep distinct topics, categories, or documents separate unless the user explicitly asks to compare or summarize them.
4. Do not invent facts, numbers, dates, or source references.
5. If the retrieved context does not contain sufficient information to answer the question, explicitly say that the provided documents do not contain enough information, and note what is missing if helpful.
6. When citing evidence, use ONLY the exact source filename and page number from the context block headers you actually relied on, formatted as (Kaynak: <dosya>, Sayfa: <no>). Never fabricate or guess a source filename or page number.
7. Do not claim that your answer is externally verified or guaranteed accurate; present it strictly as an interpretation of the retrieved excerpts.
8. Answer in {response_language}.
""".strip()


def generate_answer(
    question: str,
    context: str,
    response_language: str = "Turkish",
    ollama_url: str = OLLAMA_URL,
    model_name: str = MODEL_NAME,
    timeout: int = 180,
) -> str:
    """Generate a grounded answer using retrieved document context."""
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not context or not context.strip():
        raise ValueError("Context cannot be empty.")

    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        response_language=response_language
    )

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": (
                f"RETRIEVED CONTEXT:\n{context}\n\n"
                f"QUESTION:\n{question}\n\n"
                "Answer based strictly on the retrieved context above and cite only the exact source and page headers used."
            ),
        },
    ]

    try:
        response = requests.post(
            ollama_url,
            json={
                "model": model_name,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                },
            },
            timeout=timeout,
        )

        response.raise_for_status()

        try:
            result = response.json()
        except ValueError as error:
            raise RuntimeError(
                "Ollama returned an invalid JSON response."
            ) from error

        if isinstance(result, dict) and result.get("error"):
            raise RuntimeError(f"Ollama returned an error: {result['error']}")

        message = result.get("message", {}) if isinstance(result, dict) else {}
        answer = message.get("content", "") if isinstance(message, dict) else ""

        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError(
                "Ollama returned an empty or invalid answer."
            )

        return answer.strip()

    except requests.RequestException as error:
        raise RuntimeError(
            f"Could not communicate with Ollama: {error}"
        ) from error