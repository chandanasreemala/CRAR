from __future__ import annotations

import math
import re
from collections import defaultdict

from .metrics import extract_final_answer, normalize
from .prompts import SYSTEM_PROMPT, closed_book_prompt, evidence_prompt
from .schemas import GeneratedAnswer


class LlamaAnswerGenerator:
    def __init__(
        self,
        model_name: str,
        dtype: str,
        device_map: str,
        max_new_tokens: int,
        samples: int,
        temperature: float,
        top_p: float,
        local_files_only: bool = False,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=getattr(torch, dtype),
            device_map=device_map,
            local_files_only=local_files_only,
        ).eval()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.max_new_tokens = max_new_tokens
        self.samples = samples
        self.temperature = temperature
        self.top_p = top_p

    def _inputs(self, system_prompt: str, user_prompt: str):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        batch = self.tokenizer(rendered, return_tensors="pt")
        device = self.model.get_input_embeddings().weight.device
        return {key: value.to(device) for key, value in batch.items()}

    def generate_text(
        self, system_prompt: str, user_prompt: str, max_new_tokens: int | None = None
    ) -> str:
        """Generate one free-form response with the experiment decoding settings."""
        batch = self._inputs(system_prompt, user_prompt)
        input_length = batch["input_ids"].shape[1]
        output = self.model.generate(
            **batch,
            max_new_tokens=max_new_tokens or self.max_new_tokens,
            do_sample=True,
            temperature=self.temperature,
            top_p=self.top_p,
            num_return_sequences=1,
            pad_token_id=self.tokenizer.pad_token_id,
        )[0, input_length:]
        return self.tokenizer.decode(output, skip_special_tokens=True).strip()

    def _answer_token_confidence(self, token_ids, logprobs) -> float:
        chunks = [
            self.tokenizer.decode(
                [int(token_id)], skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            for token_id in token_ids
        ]
        text = "".join(chunks)
        marker = list(re.finditer(r"\[Final Answer\]\s*:", text, re.I))
        selected = []
        if marker:
            start = marker[-1].end()
            while start < len(text) and text[start].isspace() and text[start] != "\n":
                start += 1
            newline = text.find("\n", start)
            end = newline if newline >= 0 else len(text)
            cursor = 0
            for index, chunk in enumerate(chunks):
                chunk_end = cursor + len(chunk)
                if chunk_end > start and cursor < end:
                    selected.append(float(logprobs[index]))
                cursor = chunk_end
        if not selected:
            selected = [float(value) for value in logprobs]
        return float(math.exp(sum(selected) / len(selected))) if selected else 0.0

    def generate(self, question: str, evidence: list[str] | None = None) -> GeneratedAnswer:
        prompt = evidence_prompt(question, evidence) if evidence else closed_book_prompt(question)
        batch = self._inputs(SYSTEM_PROMPT, prompt)
        input_length = batch["input_ids"].shape[1]
        outputs = self.model.generate(
            **batch,
            max_new_tokens=self.max_new_tokens,
            do_sample=True,
            temperature=self.temperature,
            top_p=self.top_p,
            num_return_sequences=self.samples,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        transition_scores = self.model.compute_transition_scores(
            outputs.sequences,
            outputs.scores,
            getattr(outputs, "beam_indices", None),
            normalize_logits=True,
        )
        samples = []
        groups: dict[str, list[int]] = defaultdict(list)
        for index, sequence in enumerate(outputs.sequences):
            generated_ids = sequence[input_length:]
            response = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            answer = extract_final_answer(response)
            confidence = self._answer_token_confidence(
                generated_ids.tolist(), transition_scores[index].tolist()
            )
            samples.append(
                {
                    "response": response,
                    "answer": answer,
                    "token_confidence": confidence,
                }
            )
            groups[normalize(answer)].append(index)
        winning_group = max(
            groups.values(),
            key=lambda indexes: (
                len(indexes),
                max(samples[index]["token_confidence"] for index in indexes),
            ),
        )
        representative = max(
            winning_group, key=lambda index: samples[index]["token_confidence"]
        )
        chosen = samples[representative]
        return GeneratedAnswer(
            response=chosen["response"],
            answer=chosen["answer"],
            token_confidence=float(chosen["token_confidence"]),
            consistency=len(winning_group) / len(samples),
            samples=samples,
        )
