"""Choose the LLM engine and count what it is asked to do.

`llama_engine.py` and `openai_engine.py` are verbatim copies of SUNAR's
`dexter/llms` engines. SUNAR runs every Hugging Face chat model (Llama, Qwen)
through `LlamaEngine`, so this factory does the same.

`CountingLLM` wraps an engine without changing it. It records how many
generation calls were made and how many sequences were sampled, which is the
cost our early stop is meant to save. It also counts tokens by re-encoding the
prompt and the returned texts with the engine's own tokenizer: prompt tokens
once per call, generated tokens summed over all sampled sequences. Text cut at a
stop marker (Self-Ask steps) is counted after the cut, so it is a slight
undercount there. The OpenAI engine has no local tokenizer: tokens stay None.
"""
from __future__ import annotations


def get_llm_engine(model_name: str, temperature: float = 0.3, top_n: int = 1):
    """SUNAR's orchestrator, reduced to the two engines this project uses."""
    if model_name.lower().startswith("gpt-"):
        # Imported lazily: SUNAR's OpenAI engine reads OPENAI_KEY at import time.
        # Note: SUNAR's engine always calls "gpt-3.5-turbo", whatever model_name says.
        from .openai_engine import OpenAIEngine

        return OpenAIEngine("", model_name, temperature, top_n)
    from .llama_engine import LlamaEngine

    return LlamaEngine("", model_name, temperature, top_n)


class CountingLLM:
    """Pass-through wrapper that counts calls and sampled sequences."""

    def __init__(self, engine, is_openai: bool = False):
        self.engine = engine
        self.top_n = engine.top_n
        self.is_openai = is_openai
        self.tokenizer = getattr(getattr(engine, "pipeline", None), "tokenizer", None)
        self.reset()

    def reset(self) -> None:
        self.calls = 0
        self.sequences = 0
        self.prompt_tokens = self.generated_tokens = 0 if self.tokenizer else None
        self.last_sampled: dict = {}  # tokens of the latest multi-sample (batch) call

    def snapshot(self) -> dict:
        return {"llm_calls": self.calls, "llm_sequences": self.sequences,
                "prompt_tokens": self.prompt_tokens, "generated_tokens": self.generated_tokens}

    def _tokens(self, user_prompt, system_prompt, texts) -> dict:
        if not self.tokenizer:
            return {}
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        count = lambda text: len(self.tokenizer.encode(text, add_special_tokens=False))
        used = {"prompt_tokens": count(prompt), "generated_tokens": sum(count(t) for t in texts)}
        self.prompt_tokens += used["prompt_tokens"]
        self.generated_tokens += used["generated_tokens"]
        return used

    def _count(self, n: int) -> None:
        self.calls += 1
        self.sequences += n

    # SUNAR's OpenAI engine passes n=top_n on every call; the Hugging Face engine
    # samples top_n sequences only in the *_multiple call.
    def _single_n(self) -> int:
        return self.top_n if self.is_openai else 1

    def get_chat_completion(self, user_prompt, system_prompt, stop):
        self._count(self._single_n())
        text = self.engine.get_chat_completion(user_prompt, system_prompt, stop)
        self._tokens(user_prompt, system_prompt, [text])
        return text

    def get_chat_completion_without_stop(self, user_prompt, system_prompt):
        self._count(self._single_n())
        text = self.engine.get_chat_completion_without_stop(user_prompt, system_prompt)
        self._tokens(user_prompt, system_prompt, [text])
        return text

    def get_chat_completion_without_stop_multiple(self, user_prompt, system_prompt):
        self._count(self.top_n)
        response = self.engine.get_chat_completion_without_stop_multiple(user_prompt, system_prompt)
        self.last_sampled = self._tokens(user_prompt, system_prompt, [c.message.content for c in response.choices])
        return response
