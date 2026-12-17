import torch
import transformers
from types import SimpleNamespace

class LlamaEngine:

    def __init__(self, data, model_name="meta-llama/Llama-3.1-8B-Instruct", temperature=0.3, top_n=1, max_new_tokens=256):
        self.model_name = model_name
        self.temperature = temperature
        self.data = data
        self.top_n = top_n
        self.max_new_tokens=max_new_tokens
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.pipeline = transformers.pipeline(
            "text-generation",
            model=self.model_name,
            model_kwargs={"torch_dtype": dtype},
            device_map="auto",
        )

    def _generate(self, user_prompt: str, system_prompt: str, stop=None, n=None):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.pipeline.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        outputs = self.pipeline(prompt,
            max_new_tokens=self.max_new_tokens,
            do_sample=True,
            num_return_sequences=n or self.top_n,
            temperature=self.temperature,
            top_k=10,
            top_p=0.95,
            return_full_text=False,
            pad_token_id=self.pipeline.tokenizer.eos_token_id)
        stops = [stop] if isinstance(stop, str) else (stop or [])
        texts = []
        for output in outputs:
            text = output["generated_text"]
            positions = [text.find(marker) for marker in stops if marker and marker in text]
            if positions:
                text = text[:min(positions)]
            texts.append(text)
        return texts

    def get_llama_completion(self, system_prompt: str, user_prompt: str):
        return self._generate(user_prompt, system_prompt, n=1)[0]

    def get_chat_completion(self, user_prompt: str, system_prompt: str, stop):
        return self._generate(user_prompt, system_prompt, stop=stop, n=1)[0]

    def get_chat_completion_without_stop(self, user_prompt: str, system_prompt: str):
        return self._generate(user_prompt, system_prompt, n=1)[0]

    def get_chat_completion_without_stop_multiple(self, user_prompt: str, system_prompt: str):
        texts = self._generate(user_prompt, system_prompt, n=self.top_n)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text)) for text in texts]
        )
