"""Reuse local DRAGIN classes without editing their source or inference methods."""
import ast
import logging
from types import SimpleNamespace
from common import BASE, PROJECT, digest

# [PATHS] Verbatim copies of DRAGIN/src/generate.py and DRAGIN/src/data.py.
DRAGIN_SOURCE = BASE / 'original/generate.py'
DATA_SOURCE = BASE / 'original/data.py'
CLASS_NAMES = {'BasicGenerator', 'Counter', 'BasicRAG', 'SingleRAG', 'TokenRAG', 'AttnWeightRAG'}
METHODS = {'dragin': 'AttnWeightRAG', 'flare': 'TokenRAG', 'wo-rag': 'BasicRAG', 'sr-rag': 'SingleRAG'}


def class_tree(path, names):
    """Compile the original class nodes; avoid importing unused BM25/SGPT dependencies."""
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in names]
    if {n.name for n in nodes} != set(names):
        raise ValueError(f'Missing expected original classes in {path}')
    return ast.Module(body=nodes, type_ignores=[])


def original_classes():
    import numpy as np
    import spacy
    import torch
    from math import exp
    from scipy.special import softmax
    namespace = {'__name__': 'local_dragin_baselines', 'np': np, 'torch': torch,
                 'nlp': spacy.load('en_core_web_sm'), 'exp': exp, 'softmax': softmax,
                 'logger': logging.getLogger(__name__)}
    exec(compile(class_tree(DRAGIN_SOURCE, CLASS_NAMES), str(DRAGIN_SOURCE), 'exec'), namespace)
    return SimpleNamespace(**namespace)


def demonstrations(fewshot=6):
    tree = ast.parse(DATA_SOURCE.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'WikiMultiHopQA')
    assignment = next(n for n in cls.body if isinstance(n, ast.AnnAssign) and n.target.id == 'examplars')
    examples = ast.literal_eval(assignment.value)
    if not 0 <= fewshot <= len(examples):
        raise ValueError(f'fewshot must be between 0 and {len(examples)}')
    return [{'question': e['question'], 'case': f"Question: {e['question']}\nAnswer: {e['cot']} So the answer is {e['answer']}.", 'ctxs': []}
            for e in examples[:fewshot]]


def build_generator(original, model_name, dtype='bfloat16', device_map='auto', local_files_only=False):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    # Initialization compatibility only. Generation and attention algorithms remain inherited.
    generator = original.BasicGenerator.__new__(original.BasicGenerator)
    generator.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    generator.model_config = AutoConfig.from_pretrained(model_name, local_files_only=local_files_only)
    generator.model = AutoModelForCausalLM.from_pretrained(
        model_name, device_map=device_map, torch_dtype=getattr(torch, dtype),
        attn_implementation='eager', local_files_only=local_files_only,
    ).eval()
    probe = generator.tokenizer.tokenize(' word')
    generator.space_token = 'Ġ' if any(t.startswith('Ġ') for t in probe) else '▁'
    if generator.tokenizer.pad_token is None:
        generator.tokenizer.pad_token = generator.tokenizer.eos_token
    generator.model.generation_config.pad_token_id = generator.tokenizer.pad_token_id
    # Original QFS passes CPU IDs to the model; place them at the embedding device.
    def place_inputs(module, args, kwargs):
        device = module.get_input_embeddings().weight.device
        args = tuple(v.to(device) if torch.is_tensor(v) else v for v in args)
        kwargs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in kwargs.items()}
        return args, kwargs
    generator.model.register_forward_pre_hook(place_inputs, with_kwargs=True)
    return generator


def build_method(original, method, generator, retriever, config):
    cls = getattr(original, METHODS[method])
    # Bypass BasicRAG's hard-coded BM25/SGPT construction, retaining all algorithm methods.
    model = cls.__new__(cls)
    for key, value in config.items():
        setattr(model, key, value)
    model.method = {'dragin': 'dragin', 'flare': 'token', 'wo-rag': 'non-retrieval', 'sr-rag': 'single-retrieval'}[method]
    model.query_formulation = 'real_words' if method == 'dragin' else 'direct'
    model.generator = generator
    model.counter = original.Counter()
    model.retrieval_events = []
    def retrieve(query, topk=1, max_query_length=64):
        model.counter.retrieve += 1
        # Use SPLADE's configured query truncation, not BM25's LLM-token truncation.
        hits = retriever.search(query, max(topk, max(config['retrieval_ks'])))
        model.retrieval_events.append({'query': query, 'hits': hits, 'context_doc_ids': [d['doc_id'] for d in hits[:topk]]})
        return [retriever.text(d['doc_id']) for d in hits[:topk]]
    model.retrieve = retrieve
    return model


def source_fingerprints():
    return {str(p.relative_to(PROJECT)): digest(p) for p in [DRAGIN_SOURCE, DATA_SOURCE]}
