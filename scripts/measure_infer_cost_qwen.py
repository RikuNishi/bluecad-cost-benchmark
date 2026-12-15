#!/usr/bin/env python3
"""Measure Qwen3-VL inference cost with a manual greedy decode loop.

Two cache modes (see docs/INFER_COST_PLAN.md):

- nocache: processor -> model prefill (vision tower inside) -> manual
  argmax decode, identical prompt/image order/parse to run_qwen_eval.py.
- cache: candidate-render vision embeddings (image_embeds + DeepStack
  features) are precomputed once into a CPU safetensors cache. A query
  loads only its drawing, computes the drawing's vision embeddings,
  transfers the candidate embeddings to the GPU, assembles inputs_embeds
  by scattering image embeddings into the image-token positions, builds
  mRoPE position ids with get_rope_index, then runs the full LLM prefill
  and the same decode loop. Only the candidate vision-tower compute is
  saved; LLM prefill is per query in both modes.

Vision-tower time is measured with forward hooks in both modes.
--check-equivalence compares the cache path against the nocache path
(input_ids, image embeddings, prefill logits, generated tokens) and the
manual decode loop against model.generate.

Memory discipline (v2): the model loads with
attn_implementation='sdpa' (recorded in run metadata), every inference
forward runs under torch.inference_mode(), prefill computes logits only
for the last position (base-model hidden states -> lm_head on the final
position, equivalent to logits_to_keep=1), and per-query GPU tensors
are explicitly released before the next query. v1 ran forwards with
grad enabled and the default (eager) attention, which retained
autograd-saved activations and materialized attention matrices and OOMed
on a 22 GiB L4; see docs/INFER_COST_PLAN.md.

DeepStack normalization (v3): transformers 5.24.1
Qwen3VLModel.get_image_features returns pooler_output as a tuple of
per-image tensors and deepstack_features as a list (layer-major) of
per-image split tuples, while the text model expects
deepstack_visual_embeds as a list of per-layer tensors concatenated
over images. extract_image_embeds normalizes Tensor / tuple / list /
dict / ModelOutput nestings into that layer-major form with shape
validation; v2 treated each split tuple as a tensor and crashed in
the cache path (AttributeError: 'tuple' object has no attribute
'detach').

Adapter-application guard (v4): the v3 qwen_ft measurement silently
ran with the 32-sample smoke adapter (qwen_smoke_ft) instead of the
Phase 4-2 adapter, because the notebook copy cell selected among
same-size adapter directories with a lexicographic max() tie-break.
FT then behaved like the base model. v4 refuses to measure unless
the adapter demonstrably took effect: the adapter file's SHA-256
must match the expected value from the config, PEFT loads with
strict_adapter_check='error', every LoRA target module named by the
adapter file must be matched with trained B-matrix norms, and the
merged model's first-token logits on a fixed probe item must differ
from the base model's by more than a threshold. The verification
result is recorded in the load cost record and every block summary.
See docs/INFER_COST_PLAN.md §3.3.

GPU-only imports happen inside functions so this module imports on a
CPU-only machine.
"""
import argparse
import hashlib
import inspect
import json
import sys
import time
import warnings
from collections.abc import Mapping
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bluecad_cost import infercost
from bluecad_cost.costlog import CostRecord, append_cost_record
from bluecad_cost.itemmap import load_items, map_path
from bluecad_cost.runwrap import record_run
from bluecad_cost.scoring import parse_prediction, score
from run_qwen_eval import MODEL_ID, resolve_prompt

MEASURE_VERSION = 4
ATTN_IMPLEMENTATION = 'sdpa'
TASKS = ('task1', 'task1_dim', 'task2')
TASK_ID = {'task1': '1', 'task1_dim': '1', 'task2': '2'}
PER_QUERY_FIELDS = [
    'condition', 'task', 'cache_mode', 'rep', 'item_index', 'id', 'answer',
    'pred', 'correct', 'total_ms', 'load_ms', 'processor_ms', 'transfer_ms',
    'vision_ms', 'assemble_ms', 'prefill_ms', 'prefill_total_ms', 'decode_ms',
    'overhead_ms', 'n_generated_tokens', 'n_decode_steps', 'n_image_tokens',
    'prompt_tokens', 'first_token_id',
]
SUMMARY_FIELDS = [
    'condition', 'task', 'cache_mode', 'rep', 'status', 'n_items',
    'accuracy_all', 'accuracy_answered', 'answer_rate',
    'latency_mean_ms', 'latency_p50_ms', 'latency_p95_ms',
    'latency_min_ms', 'latency_max_ms', 'pass_wall_seconds',
    'throughput_qps', 'peak_vram_allocated_gb', 'peak_vram_reserved_gb',
    'baseline_vram_allocated_gb', 'energy_j_per_query_gross',
    'energy_j_per_query_net', 'mean_power_watts', 'idle_power_watts',
    'power_method', 'n_power_samples', 'warmup_n', 'warmup_seconds',
    'load_mean_ms', 'processor_mean_ms', 'transfer_mean_ms',
    'vision_mean_ms', 'assemble_mean_ms', 'prefill_mean_ms',
    'decode_mean_ms', 'overhead_mean_ms', 'mean_generated_tokens',
    'mean_image_tokens', 'gpu_name', 'model_id', 'revision',
    'adapter_sha256', 'adapter_modules_expected', 'adapter_modules_matched',
    'adapter_b_norm_median', 'probe_logit_max_abs_diff', 'adapter_smoke_pass',
    'cache_file_bytes', 'limit', 'seed',
    'max_new_tokens', 'attn_implementation', 'mem_trace',
    'mem_trace_growth_gb', 'fingerprint',
]


def parse_csv_list(text, allowed, what):
    values = [v.strip() for v in str(text).split(',') if v.strip()]
    if not values or len(set(values)) != len(values) or any(v not in allowed for v in values):
        raise ValueError(f'invalid {what}: {text!r} (allowed: {allowed})')
    return values


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _pkg_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def sync(torch):
    torch.cuda.synchronize()


def timed(torch, fn):
    sync(torch)
    start = time.perf_counter()
    result = fn()
    sync(torch)
    return result, (time.perf_counter() - start) * 1000.0


def pool_paths(items_by_task):
    paths = set()
    for task, items in items_by_task.items():
        for item in items:
            paths.update([item['render_path']] if task != 'task2' else item['render_paths'])
    return sorted(paths)


class VisionTimer:
    """Accumulate vision-tower forward time via hooks (CUDA-synchronized)."""

    def __init__(self, torch, visual_module):
        self.torch = torch
        self.total_ms = 0.0
        self.calls = 0
        self._start = None

        def pre_hook(module, args, kwargs):
            sync(torch)
            self._start = time.perf_counter()

        def hook(module, args, kwargs, output):
            sync(torch)
            if self._start is not None:
                self.total_ms += (time.perf_counter() - self._start) * 1000.0
                self.calls += 1
                self._start = None

        self._handles = [
            visual_module.register_forward_pre_hook(pre_hook, with_kwargs=True),
            visual_module.register_forward_hook(hook, with_kwargs=True),
        ]

    def reset(self):
        self.total_ms = 0.0
        self.calls = 0
        self._start = None

    def close(self):
        for handle in self._handles:
            handle.remove()


_MISSING = object()
_POOLER_KEYS = ('pooler_output', 'image_embeds', 'embeds')
_DEEPSTACK_KEYS = ('deepstack_features', 'deepstack_visual_embeds')
_UNWRAP_KEYS = _DEEPSTACK_KEYS + _POOLER_KEYS + ('features', 'tensors', 'layers')


def _is_tensor_like(value, is_tensor=None):
    if is_tensor is not None:
        return bool(is_tensor(value))
    return hasattr(value, 'shape') and hasattr(value, 'detach') and hasattr(value, 'cpu')


def _is_sequence(value):
    return isinstance(value, (list, tuple))


def _shape(value):
    shape = getattr(value, 'shape', None)
    if shape is None:
        raise TypeError(f'expected a tensor-like value with .shape, got {type(value).__name__}')
    return tuple(int(x) for x in shape)


def _cat_tensors(tensors, cat=None, torch=None):
    tensors = list(tensors)
    if not tensors:
        raise ValueError('cannot concatenate an empty tensor sequence')
    if len(tensors) == 1:
        return tensors[0]
    if cat is None and torch is not None:
        cat = torch.cat
    if cat is None:
        raise TypeError('tensor concatenation requires torch or an injected cat callable')
    return cat(tensors, dim=0)


def _mapping_value(value, keys):
    if isinstance(value, Mapping):
        for key in keys:
            if key in value and value[key] is not None:
                return value[key]
        return _MISSING
    for key in keys:
        if hasattr(value, key):
            found = getattr(value, key)
            if found is not None:
                return found
    return _MISSING


def _unwrap_named(value, keys=_UNWRAP_KEYS):
    """Recursively unwrap dict/ModelOutput wrappers around feature values."""
    for _ in range(16):
        found = _mapping_value(value, keys)
        if found is _MISSING:
            return value
        value = found
    raise ValueError('feature wrapper nesting too deep')


def _sorted_mapping_items(mapping):
    def sort_key(item):
        key = item[0]
        return (0, int(key), '') if str(key).isdigit() else (1, 0, str(key))
    return sorted(mapping.items(), key=sort_key)


def _tensor_sequence(value, is_tensor=None):
    """Flatten nested containers into an ordered list of tensors.

    Only used within one grouping level (per-image chunks of one layer,
    or the per-image image embeds), where flattening preserves order.
    """
    value = _unwrap_named(value)
    if _is_tensor_like(value, is_tensor):
        return [value]
    if isinstance(value, Mapping):
        sequence = []
        for _, item in _sorted_mapping_items(value):
            sequence.extend(_tensor_sequence(item, is_tensor))
        return sequence
    if _is_sequence(value):
        sequence = []
        for item in value:
            sequence.extend(_tensor_sequence(item, is_tensor))
        return sequence
    raise TypeError(f'expected tensor or nested tensor container, got {type(value).__name__}')


def _validate_feature_tensor(tensor, expected_tokens=None, expected_hidden_dim=None,
                             what='feature tensor'):
    shape = _shape(tensor)
    if len(shape) != 2:
        raise ValueError(f'{what} must be 2D [tokens, hidden], got shape {shape}')
    tokens, hidden = shape
    if expected_tokens is not None and tokens != int(expected_tokens):
        raise ValueError(f'{what} has {tokens} tokens, expected {int(expected_tokens)}')
    if expected_hidden_dim is not None and hidden != int(expected_hidden_dim):
        raise ValueError(f'{what} has hidden dim {hidden}, expected {int(expected_hidden_dim)}')
    return tokens, hidden


def _normalize_image_embeds(embeds, split_sizes=None, expected_hidden_dim=None,
                            is_tensor=None, cat=None, torch=None):
    embeds = _unwrap_named(embeds, _POOLER_KEYS + ('features',))
    total_tokens = sum(split_sizes) if split_sizes is not None else None
    if _is_tensor_like(embeds, is_tensor):
        shape = _shape(embeds)
        if len(shape) == 3:
            if split_sizes is None or len(split_sizes) != shape[0] or \
                    any(int(s) != shape[1] for s in split_sizes):
                raise ValueError(
                    f'3D image embeds shape {shape} does not match split sizes {split_sizes}')
            parts = [embeds[i] for i in range(shape[0])]
            return _cat_tensors(parts, cat, torch)
        _validate_feature_tensor(embeds, total_tokens, expected_hidden_dim, 'image embeds')
        return embeds
    sequence = _tensor_sequence(embeds, is_tensor)
    if split_sizes is not None and len(sequence) != len(split_sizes):
        raise ValueError(
            f'image embeds split count {len(sequence)} != image count {len(split_sizes)}')
    hidden = expected_hidden_dim
    for index, tensor in enumerate(sequence):
        expected = split_sizes[index] if split_sizes is not None else None
        _, tensor_hidden = _validate_feature_tensor(
            tensor, expected, hidden, f'image embeds[{index}]')
        hidden = tensor_hidden
    return _cat_tensors(sequence, cat, torch)


def _group_token_counts(groups):
    return [[_shape(tensor)[0] if len(_shape(tensor)) == 2 else None
             for tensor in group] for group in groups]


def _matches_layer_major(groups, split_sizes, expected_layers, total_tokens):
    """Groups are layers; each group holds per-image chunks of one layer."""
    if expected_layers is not None and len(groups) != int(expected_layers):
        return False
    for group in groups:
        if not group:
            return False
        tokens = [_shape(tensor)[0] if len(_shape(tensor)) == 2 else None for tensor in group]
        if any(t is None for t in tokens):
            return False
        if split_sizes is not None and len(group) == len(split_sizes):
            if tokens != [int(s) for s in split_sizes]:
                return False
        elif total_tokens is not None and sum(tokens) != int(total_tokens):
            return False
    return True


def _matches_image_major(groups, split_sizes, expected_layers):
    """Groups are images; each group holds one tensor per layer."""
    if split_sizes is None or len(groups) != len(split_sizes) or not groups:
        return False
    n_layers = len(groups[0])
    if n_layers == 0:
        return False
    if expected_layers is not None and n_layers != int(expected_layers):
        return False
    for index, group in enumerate(groups):
        if len(group) != n_layers:
            return False
        for tensor in group:
            shape = _shape(tensor)
            if len(shape) != 2 or shape[0] != int(split_sizes[index]):
                return False
    return True


def _normalize_deepstack_features(deep, split_sizes=None, expected_layers=None,
                                  expected_hidden_dim=None, is_tensor=None,
                                  cat=None, torch=None):
    """Normalize DeepStack features to a layer-major list of tensors.

    transformers 5.24.1 Qwen3VLModel.get_image_features returns
    deepstack_features as a list (one entry per DeepStack layer) of
    tuples produced by torch.split over images; the vision tower
    itself returns a list of per-layer concatenated tensors. Both, and
    image-major or dict/ModelOutput nestings of them, normalize to
    [layer0 [total_tokens, hidden], layer1 ..., layer2 ...], the form
    Qwen3VLTextModel expects as deepstack_visual_embeds. Layer-major
    is preferred when both orientations match the shapes (it is the
    transformers convention); anything else fails explicitly.
    """
    if deep is None:
        if expected_layers:
            raise ValueError('deepstack features are missing but layers were expected')
        return []
    deep = _unwrap_named(deep, _DEEPSTACK_KEYS)
    total_tokens = sum(split_sizes) if split_sizes is not None else None

    def finish(layers):
        if expected_layers is not None and len(layers) != int(expected_layers):
            raise ValueError(
                f'deepstack layer count {len(layers)} != expected {int(expected_layers)}')
        hidden = expected_hidden_dim
        for index, tensor in enumerate(layers):
            _, tensor_hidden = _validate_feature_tensor(
                tensor, total_tokens, hidden, f'deepstack layer {index}')
            hidden = tensor_hidden
        return list(layers)

    if _is_tensor_like(deep, is_tensor):
        shape = _shape(deep)
        if len(shape) == 2:
            if expected_layers not in (None, 1):
                raise ValueError(
                    f'single deepstack tensor shape {shape} cannot provide '
                    f'{int(expected_layers)} layers')
            return finish([deep])
        if len(shape) == 3:
            return finish([deep[i] for i in range(shape[0])])
        raise ValueError(f'deepstack tensor must be 2D or 3D, got shape {shape}')

    if isinstance(deep, Mapping):
        deep = [item for _, item in _sorted_mapping_items(deep)]
    if not _is_sequence(deep):
        raise TypeError(f'unexpected deepstack feature container: {type(deep).__name__}')
    elements = [_unwrap_named(element, _DEEPSTACK_KEYS) for element in deep]
    if not elements:
        return finish([])
    tensor_flags = [_is_tensor_like(element, is_tensor) for element in elements]
    if all(tensor_flags):
        tensors = elements
        token_counts = []
        for tensor in tensors:
            shape = _shape(tensor)
            token_counts.append(shape[0] if len(shape) == 2 else None)
        if total_tokens is not None and all(t == int(total_tokens) for t in token_counts):
            return finish(tensors)
        if split_sizes is not None and len(tensors) == len(split_sizes) and \
                token_counts == [int(s) for s in split_sizes] and \
                expected_layers in (None, 1):
            return finish([_cat_tensors(tensors, cat, torch)])
        if total_tokens is None:
            return finish(tensors)
        raise ValueError(
            f'deepstack tensor sequence shapes {[ _shape(t) for t in tensors ]} do not '
            f'match split sizes {split_sizes} / expected layers {expected_layers}')
    if any(tensor_flags):
        raise TypeError('mixed tensor and grouped deepstack features are ambiguous')
    groups = [_tensor_sequence(element, is_tensor) for element in elements]
    if _matches_layer_major(groups, split_sizes, expected_layers, total_tokens):
        return finish([_cat_tensors(group, cat, torch) for group in groups])
    if _matches_image_major(groups, split_sizes, expected_layers):
        return finish([_cat_tensors([group[k] for group in groups], cat, torch)
                       for k in range(len(groups[0]))])
    raise ValueError(
        f'unrecognized deepstack feature structure: group token counts '
        f'{_group_token_counts(groups)}, split sizes {split_sizes}, '
        f'expected layers {expected_layers}')


def _deep_total_tokens(deep, is_tensor=None):
    try:
        deep = _unwrap_named(deep, _DEEPSTACK_KEYS)
        if _is_tensor_like(deep, is_tensor):
            shape = _shape(deep)
            return shape[0] if len(shape) == 2 else shape[1] if len(shape) == 3 else None
        if isinstance(deep, Mapping):
            deep = [item for _, item in _sorted_mapping_items(deep)]
        if _is_sequence(deep) and deep:
            first = _unwrap_named(deep[0], _DEEPSTACK_KEYS)
            if _is_tensor_like(first, is_tensor):
                return _shape(first)[0]
            return sum(_shape(t)[0] for t in _tensor_sequence(first, is_tensor))
    except (TypeError, ValueError, IndexError):
        return None
    return None


def _unpack_image_feature_outputs(outputs, split_sizes=None, expected_layers=None,
                                  expected_hidden_dim=None, is_tensor=None,
                                  cat=None, torch=None):
    if _is_tensor_like(outputs, is_tensor):
        return outputs, None
    pooler = _mapping_value(outputs, _POOLER_KEYS)
    deep = _mapping_value(outputs, _DEEPSTACK_KEYS)
    if pooler is not _MISSING:
        return pooler, (None if deep is _MISSING else deep)
    if isinstance(outputs, Mapping):
        for key in ('image', 'images', 'vision', 'visual'):
            if key in outputs:
                return _unpack_image_feature_outputs(
                    outputs[key], split_sizes, expected_layers,
                    expected_hidden_dim, is_tensor, cat, torch)
        raise TypeError(f'feature output mapping has no pooler_output: {sorted(outputs)}')
    if _is_sequence(outputs):
        elements = list(outputs)
        if len(elements) == 2:
            return elements[0], elements[1]
        if len(elements) > 2:
            # ModelOutput.to_tuple order: last_hidden_state, ..., pooler_output,
            # deepstack_features. Pick the pooler by token total.
            deep_raw = elements[-1]
            total = sum(split_sizes) if split_sizes is not None else \
                _deep_total_tokens(deep_raw, is_tensor)
            for candidate in elements[:-1]:
                try:
                    normalized = _normalize_image_embeds(
                        candidate, split_sizes=split_sizes,
                        expected_hidden_dim=expected_hidden_dim,
                        is_tensor=is_tensor, cat=cat, torch=torch)
                except (TypeError, ValueError):
                    continue
                if total is None or _shape(normalized)[0] == int(total):
                    return candidate, deep_raw
            raise TypeError('could not locate pooler_output in tuple feature output')
    raise TypeError(f'unexpected get_image_features output: {type(outputs).__name__}')


def _derive_split_sizes(embeds_raw, embeds, is_tensor=None):
    try:
        raw = _unwrap_named(embeds_raw, _POOLER_KEYS + ('features',))
        if _is_tensor_like(raw, is_tensor):
            shape = _shape(raw)
            if len(shape) == 3:
                return [shape[1]] * shape[0]
            return [shape[0]]
        splits = [_shape(t)[0] for t in _tensor_sequence(raw, is_tensor)]
        if splits and sum(splits) == _shape(embeds)[0]:
            return splits
    except (TypeError, ValueError, IndexError):
        pass
    return [_shape(embeds)[0]]


def extract_image_embeds(outputs, torch=None, *, split_sizes=None,
                         expected_deepstack_layers=None, expected_hidden_dim=None,
                         is_tensor=None, cat=None):
    """Normalize get_image_features outputs to (embeds, deepstack list).

    embeds is one [total_tokens, hidden] tensor; the deepstack list is
    layer-major, one [total_tokens, hidden] tensor per DeepStack layer
    (the deepstack_visual_embeds form the text model consumes).
    split_sizes holds the per-image merged-token counts in image order;
    when omitted it is derived from the embeds structure.
    """
    if is_tensor is None and torch is not None:
        is_tensor = lambda value: isinstance(value, torch.Tensor)
    if cat is None and torch is not None:
        cat = torch.cat
    if split_sizes is not None:
        split_sizes = [int(s) for s in split_sizes]
    embeds_raw, deep_raw = _unpack_image_feature_outputs(
        outputs, split_sizes, expected_deepstack_layers,
        expected_hidden_dim, is_tensor, cat, torch)
    embeds = _normalize_image_embeds(
        embeds_raw, split_sizes=split_sizes,
        expected_hidden_dim=expected_hidden_dim,
        is_tensor=is_tensor, cat=cat, torch=torch)
    if split_sizes is None:
        split_sizes = _derive_split_sizes(embeds_raw, embeds, is_tensor)
    deep_list = _normalize_deepstack_features(
        deep_raw, split_sizes=split_sizes,
        expected_layers=expected_deepstack_layers,
        expected_hidden_dim=expected_hidden_dim or _shape(embeds)[1],
        is_tensor=is_tensor, cat=cat, torch=torch)
    return embeds, deep_list


def detach_cpu_tensor(tensor):
    if not hasattr(tensor, 'detach') or not hasattr(tensor, 'cpu'):
        raise TypeError(
            f'expected a tensor with detach/cpu, got {type(tensor).__name__}')
    return tensor.detach().cpu()


def detach_cpu_tensors(tensors):
    return [detach_cpu_tensor(tensor) for tensor in tensors]


class QwenVisionCache:
    """CPU safetensors cache of candidate vision embeddings."""

    def __init__(self, cache_path, meta_path):
        self.cache_path = Path(cache_path)
        self.meta = json.loads(Path(meta_path).read_text())
        self.paths = self.meta['paths']
        self.index = {p: i for i, p in enumerate(self.paths)}
        self.offsets = self.meta['offsets']
        self.grids = self.meta['grids']
        self._handle = None
        self._torch_data = None
        if self.cache_path.suffix == '.safetensors':
            from safetensors import safe_open
            self._handle = safe_open(str(self.cache_path), framework='pt', device='cpu')
        else:
            import torch
            self._torch_data = torch.load(self.cache_path, map_location='cpu', weights_only=True)

    def get_grid(self, path):
        return self.grids[self.index[path]]

    def get(self, path):
        i = self.index[path]
        start, end = self.offsets[i], self.offsets[i + 1]
        if self._handle is not None:
            embeds = self._handle.get_slice('image_embeds_concat')[start:end]
            deep = [self._handle.get_slice(f'deepstack_{k}_concat')[start:end]
                    for k in range(self.meta['n_deepstack_layers'])]
        else:
            embeds = self._torch_data['image_embeds_concat'][start:end]
            deep = [self._torch_data[f'deepstack_{k}_concat'][start:end]
                    for k in range(self.meta['n_deepstack_layers'])]
        expected_tokens = end - start
        hidden_dim = self.meta.get('hidden_dim')
        _validate_feature_tensor(embeds, expected_tokens, hidden_dim,
                                 f'cached image embeds for {path}')
        for k, tensor in enumerate(deep):
            _validate_feature_tensor(tensor, expected_tokens, hidden_dim,
                                     f'cached deepstack layer {k} for {path}')
        return embeds, deep, self.grids[i], expected_tokens


class QwenRunner:
    def __init__(self, spec, adapter_path, revision, cost_log, max_new_tokens,
                 probe_item=None, expected_adapter_sha256=None):
        import torch
        self.torch = torch
        self.spec = spec
        self.model_id = spec['model_id']
        self.revision = revision
        self.max_new_tokens = int(max_new_tokens)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('A BF16-capable CUDA GPU is required')
        self.gpu_name = torch.cuda.get_device_name(0)
        self.adapter_sha256 = ''
        self.adapter_smoke = {}
        if adapter_path:
            weights = Path(adapter_path) / 'adapter_model.safetensors'
            if not weights.exists():
                raise FileNotFoundError(f'adapter weights not found: {weights}')
            self.adapter_sha256 = sha256_file(weights)
            if not expected_adapter_sha256:
                raise RuntimeError(
                    'adapter measurement requires an expected adapter SHA-256 '
                    '(config expected_adapter_sha256 or '
                    '--expected-adapter-sha256); refusing to measure an '
                    'unverified adapter file')
            if self.adapter_sha256 != expected_adapter_sha256:
                raise RuntimeError(
                    f'adapter SHA-256 mismatch: {weights} has '
                    f'{self.adapter_sha256}, expected '
                    f'{expected_adapter_sha256}; refusing to measure')
            if probe_item is None:
                raise RuntimeError(
                    'adapter measurement requires a probe item for the '
                    'adapter-application smoke check')

        from transformers import AutoModelForImageTextToText, AutoProcessor
        sync(torch)
        torch.cuda.reset_peak_memory_stats()
        load_start = time.perf_counter()
        source = adapter_path if adapter_path and (Path(adapter_path) / 'preprocessor_config.json').exists() else self.model_id
        self.processor, processor_ms = timed(torch, lambda: AutoProcessor.from_pretrained(
            source, **({} if source == adapter_path else {'revision': revision})))
        self.model, base_ms = timed(torch, lambda: AutoModelForImageTextToText.from_pretrained(
            self.model_id, revision=revision, torch_dtype=torch.bfloat16, device_map='auto',
            attn_implementation=ATTN_IMPLEMENTATION))
        self._setup_model_refs()
        adapter_ms = merge_ms = None
        if adapter_path:
            adapter_ms, merge_ms = self._load_and_verify_adapter(adapter_path, probe_item)
        self.model.eval()
        resolved_attn = getattr(self.model.config, '_attn_implementation', None) or \
            getattr(self.model.config, 'attn_implementation', None)
        if resolved_attn is not None and resolved_attn != ATTN_IMPLEMENTATION:
            raise RuntimeError(
                f'attn_implementation resolved to {resolved_attn!r}, expected '
                f'{ATTN_IMPLEMENTATION!r}; refusing to measure under a different backend')
        self.attn_implementation = resolved_attn or ATTN_IMPLEMENTATION
        self.attn_implementation_resolved = resolved_attn
        sync(torch)
        total_load = time.perf_counter() - load_start
        self.load_breakdown = {
            'processor_load_seconds': processor_ms / 1000.0,
            'base_load_seconds': base_ms / 1000.0,
            'adapter_load_seconds': (adapter_ms / 1000.0) if adapter_ms is not None else None,
            'merge_seconds': (merge_ms / 1000.0) if merge_ms is not None else None,
            'total_load_seconds': total_load,
            'vram_allocated_after_load_gb': torch.cuda.max_memory_allocated() / 1e9,
            'vram_reserved_after_load_gb': torch.cuda.max_memory_reserved() / 1e9,
            'revision': revision, 'adapter_sha256': self.adapter_sha256,
            'adapter_smoke': self.adapter_smoke,
            'transformers_version': _pkg_version('transformers'),
            'peft_version': _pkg_version('peft') if adapter_path else None,
            'attn_implementation_requested': ATTN_IMPLEMENTATION,
            'attn_implementation_resolved': self.attn_implementation_resolved,
            'inference_mode': True,
            'prefill_logits': 'last_position_only (logits_to_keep=1 equivalent)',
        }
        append_cost_record(cost_log, CostRecord(
            run_id=f'infercost-qwenload-{int(time.time())}', kind='infer_latency_model_load',
            model_id=self.model_id, items=0, wall_seconds=total_load,
            gpu_name=self.gpu_name, gpu_hours=total_load / 3600.0,
            peak_vram_gb=self.load_breakdown['vram_allocated_after_load_gb'],
            batch_size=1, precision='bf16', seed=13,
            notes=json.dumps(self.load_breakdown)))

        self.vision_timer = VisionTimer(torch, self.visual)

    def _setup_model_refs(self):
        """Bind submodule references used by the measurement paths.

        Called before adapter loading so the smoke-check probe can run
        on the base model; merge_and_unload replaces LoRA Linear
        children in place, so these references stay valid afterwards.
        """
        self.base = getattr(self.model, 'model', None) or getattr(self.model, 'base_model')
        self.language_model = self.base.language_model
        self.visual = self.base.visual
        self.embed_tokens = self.model.get_input_embeddings()
        self.lm_head = self.model.lm_head
        self.device = next(self.model.parameters()).device
        self.image_token_id = int(self.model.config.image_token_id)
        self.image_token = self.processor.tokenizer.convert_ids_to_tokens(self.image_token_id)
        self.merge_size = int(self.base.config.vision_config.spatial_merge_size)
        self.image_processor = getattr(self.processor, 'image_processor', None) or \
            getattr(self.processor, 'feature_extractor', None)
        if self.image_processor is None:
            raise RuntimeError('processor exposes no image_processor')
        self._forward_params = set(inspect.signature(self.model.forward).parameters)
        self._base_forward_params = set(inspect.signature(self.base.forward).parameters)
        eos = getattr(self.model.generation_config, 'eos_token_id', None)
        self.eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        self.eos_ids.discard(None)
        tok_eos = getattr(self.processor.tokenizer, 'eos_token_id', None)
        if tok_eos is not None:
            self.eos_ids.add(int(tok_eos))
        if not self.eos_ids:
            raise RuntimeError('no EOS token id available')

    def first_token_logits(self, item):
        """First-token logits for one item via the nocache prefill path.

        Used only by the adapter-application smoke check (base vs
        merged comparison on a fixed probe item); the measurement
        paths themselves are unchanged.
        """
        torch = self.torch
        inputs = self.process_all_images(item)
        moved = {}
        for key in ('input_ids', 'attention_mask', 'pixel_values', 'image_grid_thw',
                    'mm_token_type_ids'):
            if key in inputs and inputs[key] is not None:
                moved[key] = inputs[key].to(self.device)
        attention_mask = moved.get('attention_mask')
        if attention_mask is None:
            attention_mask = torch.ones_like(moved['input_ids'])
        prefill_kwargs = {
            'input_ids': moved['input_ids'], 'attention_mask': attention_mask,
            'pixel_values': moved['pixel_values'],
            'image_grid_thw': moved['image_grid_thw'], 'use_cache': False,
        }
        if 'mm_token_type_ids' in self._base_forward_params:
            mm_token_type_ids = moved.get('mm_token_type_ids')
            if mm_token_type_ids is None:
                mm_token_type_ids = (moved['input_ids'] == self.image_token_id).to(torch.int32)
            prefill_kwargs['mm_token_type_ids'] = mm_token_type_ids
        with torch.inference_mode():
            out = self.base(**prefill_kwargs)
            logits = self.lm_head(out.last_hidden_state[:, -1:, :])[:, -1, :]
        result = logits.detach().float().cpu()
        del out, logits, moved, inputs, prefill_kwargs
        return result

    def _load_and_verify_adapter(self, adapter_path, probe_item):
        """Load + merge the adapter, proving it took effect (v4 guard).

        Refuses to return unless every LoRA target module named by the
        adapter file was matched and loaded with trained B-matrix
        norms and merging changed the probe item's first-token logits.
        Returns (adapter_load_ms, merge_ms).
        """
        torch = self.torch
        from peft import PeftModel
        weights = Path(adapter_path) / 'adapter_model.safetensors'
        expected_paths = infercost.adapter_module_paths(
            infercost.safetensors_keys(weights))
        base_logits = self.first_token_logits(probe_item)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            peft_model, adapter_ms = timed(torch, lambda: PeftModel.from_pretrained(
                self.model, str(adapter_path), strict_adapter_check='error'))
            matched_paths, b_norms = [], []
            for name, module in peft_model.named_modules():
                if not (hasattr(module, 'lora_A') and hasattr(module, 'lora_B')):
                    continue
                path = name
                for prefix in ('base_model.model.', 'base_model.'):
                    if path.startswith(prefix):
                        path = path[len(prefix):]
                        break
                matched_paths.append(path)
                lora_b = module.lora_B
                b_module = lora_b['default'] if 'default' in lora_b else lora_b
                b_norms.append(float(b_module.weight.detach().float().norm().item()))
            self.model, merge_ms = timed(torch, lambda: peft_model.merge_and_unload())
            del peft_model
        load_warnings = [f'{w.category.__name__}: {w.message}' for w in caught]
        merged_logits = self.first_token_logits(probe_item)
        probe_diff = float((base_logits - merged_logits).abs().max().item())
        ok, reasons, stats = infercost.adapter_smoke_check(
            expected_paths, matched_paths, b_norms, probe_diff)
        self.adapter_smoke = {
            **stats,
            'adapter_smoke_pass': int(ok),
            'probe_item_id': probe_item['id'],
            'adapter_load_warnings': load_warnings,
            'expected_adapter_sha256': self.adapter_sha256,
        }
        if not ok:
            raise RuntimeError(
                'adapter-application smoke check failed; refusing to measure: '
                + '; '.join(reasons)
                + f' (adapter {adapter_path}, sha256 {self.adapter_sha256}, '
                  f'stats {stats})')
        print(f'adapter smoke check passed: {stats}', flush=True)
        return adapter_ms, merge_ms

    # -- processor helpers ----------------------------------------------
    def expected_deepstack_layers(self):
        indexes = getattr(self.visual, 'deepstack_visual_indexes', None)
        if indexes is None:
            vision_config = getattr(getattr(self.base, 'config', None), 'vision_config', None)
            indexes = getattr(vision_config, 'deepstack_visual_indexes', None)
        return len(indexes) if indexes is not None else None

    def expected_hidden_dim(self):
        config = getattr(self.base, 'config', None)
        text_config = getattr(config, 'text_config', None)
        hidden = getattr(text_config, 'hidden_size', None)
        if hidden is None:
            hidden = getattr(config, 'hidden_size', None)
        return int(hidden) if hidden is not None else None

    def chat_text(self, item):
        content = [{'type': 'image'} for _ in item['images']] + \
            [{'type': 'text', 'text': resolve_prompt(item)}]
        return self.processor.apply_chat_template(
            [{'role': 'user', 'content': content}],
            add_generation_prompt=True, tokenize=False)

    def load_pil(self, path):
        from PIL import Image
        with Image.open(path) as im:
            return im.convert('RGB')

    def process_all_images(self, item):
        images = [self.load_pil(map_path(p)) for p in item['images']]
        try:
            inputs = self.processor(text=[self.chat_text(item)], images=images,
                                    return_tensors='pt')
        finally:
            for im in images:
                im.close()
        return inputs

    def process_single_image(self, pil_image):
        out = self.image_processor(images=[pil_image], return_tensors='pt')
        pixel_values = out['pixel_values']
        grid = out['image_grid_thw']
        if isinstance(pixel_values, (list, tuple)):
            pixel_values = self.torch.cat(list(pixel_values), dim=0)
        return pixel_values, grid

    def image_token_count(self, grid):
        t, h, w = (int(x) for x in grid)
        return (t * h * w) // (self.merge_size ** 2)

    def call_get_rope_index(self, input_ids, mm_token_type_ids, image_grid_thw, attention_mask):
        fn = self.base.get_rope_index
        params = set(inspect.signature(fn).parameters)
        kwargs = {}
        if 'mm_token_type_ids' in params:
            kwargs['mm_token_type_ids'] = mm_token_type_ids
        if 'image_grid_thw' in params:
            kwargs['image_grid_thw'] = image_grid_thw
        if 'video_grid_thw' in params:
            kwargs['video_grid_thw'] = None
        if 'attention_mask' in params:
            kwargs['attention_mask'] = attention_mask
        result = fn(input_ids, **kwargs)
        if isinstance(result, (tuple, list)):
            position_ids = result[0]
            deltas = result[1] if len(result) > 1 else None
        else:
            position_ids, deltas = result, None
        if deltas is None:
            seq_len = input_ids.shape[1]
            deltas = int(position_ids.max().item()) + 1 - seq_len
        elif hasattr(deltas, 'item'):
            deltas = int(deltas.reshape(-1)[0].item())
        return position_ids, int(deltas)

    def forward_kwargs(self, extra):
        kwargs = dict(extra)
        if 'logits_to_keep' in self._forward_params:
            kwargs['logits_to_keep'] = 1
        return kwargs

    # -- decode ----------------------------------------------------------
    def decode_loop(self, first_logits, past, prompt_len, rope_delta):
        torch = self.torch
        generated = []
        logits = first_logits
        decode_steps = 0
        sync(torch)
        decode_start = time.perf_counter()
        with torch.inference_mode():
            for _ in range(self.max_new_tokens):
                next_token = int(torch.argmax(logits, dim=-1).reshape(-1)[0].item())
                generated.append(next_token)
                if next_token in self.eos_ids or len(generated) >= self.max_new_tokens:
                    break
                cache_position = prompt_len + len(generated) - 1
                mrope_pos = cache_position + rope_delta
                position_ids = torch.tensor(
                    [[cache_position], [mrope_pos], [mrope_pos], [mrope_pos]],
                    dtype=torch.long, device=self.device).reshape(4, 1, 1)
                attention_mask = torch.ones((1, cache_position + 1), dtype=torch.long,
                                            device=self.device)
                outputs = self.model(**self.forward_kwargs({
                    'input_ids': torch.tensor([[next_token]], dtype=torch.long, device=self.device),
                    'attention_mask': attention_mask,
                    'position_ids': position_ids,
                    'past_key_values': past,
                    'use_cache': True,
                }))
                past = outputs.past_key_values
                logits = outputs.logits[:, -1, :]
                del outputs, position_ids, attention_mask
                decode_steps += 1
        sync(torch)
        decode_ms = (time.perf_counter() - decode_start) * 1000.0
        del past, logits
        raw = self.processor.batch_decode([generated], skip_special_tokens=True)[0].strip()
        return generated, raw, decode_ms, decode_steps

    # -- nocache ---------------------------------------------------------
    def run_query_nocache(self, item, task, capture=False):
        torch = self.torch
        sync(torch)
        total_start = time.perf_counter()
        images, load_ms = timed(torch, lambda: [self.load_pil(map_path(p)) for p in item['images']])
        try:
            inputs, processor_ms = timed(torch, lambda: self.processor(
                text=[self.chat_text(item)], images=images, return_tensors='pt'))
        finally:
            for im in images:
                im.close()

        def transfer():
            moved = {}
            for key in ('input_ids', 'attention_mask', 'pixel_values', 'image_grid_thw',
                        'mm_token_type_ids'):
                if key in inputs and inputs[key] is not None:
                    moved[key] = inputs[key].to(self.device)
            return moved

        moved, transfer_ms = timed(torch, transfer)
        input_ids = moved['input_ids']
        attention_mask = moved.get('attention_mask')
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        mm_token_type_ids = moved.get('mm_token_type_ids')
        if mm_token_type_ids is None:
            mm_token_type_ids = (input_ids == self.image_token_id).to(torch.int32)
        image_grid_thw = moved['image_grid_thw']
        position_ids, rope_delta = self.call_get_rope_index(
            input_ids, mm_token_type_ids, image_grid_thw, attention_mask)
        self.vision_timer.reset()
        # Prefill through the base model and apply lm_head to the final
        # position only (logits_to_keep=1 equivalent): the full-vocabulary
        # logits for every prompt position are never materialized. The
        # base forward runs the vision tower and DeepStack injection
        # exactly as the top-level forward does.
        prefill_kwargs = {
            'input_ids': input_ids, 'attention_mask': attention_mask,
            'pixel_values': moved['pixel_values'], 'image_grid_thw': image_grid_thw,
            'use_cache': True,
        }
        if 'mm_token_type_ids' in self._base_forward_params:
            prefill_kwargs['mm_token_type_ids'] = mm_token_type_ids

        def prefill():
            with torch.inference_mode():
                out = self.base(**prefill_kwargs)
                logits = self.lm_head(out.last_hidden_state[:, -1:, :])[:, -1, :]
            return out.past_key_values, logits

        (past, first_logits), prefill_total_ms = timed(torch, prefill)
        vision_ms = self.vision_timer.total_ms
        n_image_tokens = int((input_ids == self.image_token_id).sum().item())
        prompt_tokens = int(input_ids.shape[1])
        generated, raw, decode_ms, decode_steps = self.decode_loop(
            first_logits, past, prompt_tokens, rope_delta)
        sync(torch)
        total_ms = (time.perf_counter() - total_start) * 1000.0
        pred = parse_prediction(raw, TASK_ID[task])
        row = {
            'id': item['id'], 'answer': item['answer'], 'pred': pred,
            'correct': int(pred == item['answer']), 'total_ms': total_ms,
            'load_ms': load_ms, 'processor_ms': processor_ms,
            'transfer_ms': transfer_ms, 'vision_ms': vision_ms,
            'assemble_ms': 0.0, 'prefill_ms': prefill_total_ms - vision_ms,
            'prefill_total_ms': prefill_total_ms, 'decode_ms': decode_ms,
            'overhead_ms': total_ms - (load_ms + processor_ms + transfer_ms
                                       + prefill_total_ms + decode_ms),
            'n_generated_tokens': len(generated), 'n_decode_steps': decode_steps,
            'n_image_tokens': n_image_tokens, 'prompt_tokens': prompt_tokens,
            'first_token_id': generated[0] if generated else '',
        }
        pred_row = {'id': item['id'], 'pred': pred, 'raw': raw,
                    'generated_token_ids': generated}
        extra = {}
        if capture:
            extra = {'input_ids': input_ids.detach().cpu(), 'image_grid_thw': image_grid_thw.detach().cpu(),
                     'first_logits': first_logits.detach().float().cpu(),
                     'generated': generated, 'position_ids': position_ids.detach().cpu()}
        del past, first_logits, moved, inputs, position_ids, prefill_kwargs
        return row, pred_row, extra

    # -- cache -----------------------------------------------------------
    def compute_image_embedding(self, pil_image):
        """Vision embeddings for one image (used by cache build/equivalence)."""
        torch = self.torch
        pixel_values, grid = self.process_single_image(pil_image)
        grid_list = [int(x) for x in grid.reshape(-1).tolist()]
        expected = self.image_token_count(grid_list)
        pixel_values = pixel_values.to(self.device)
        grid = grid.to(self.device)
        with torch.inference_mode():
            outputs = self.base.get_image_features(pixel_values, grid)
        embeds, deep = extract_image_embeds(
            outputs, torch, split_sizes=[expected],
            expected_deepstack_layers=self.expected_deepstack_layers(),
            expected_hidden_dim=self.expected_hidden_dim())
        return embeds, deep, grid_list, expected

    def build_cache_inputs(self, item, cache):
        """Assemble cache-mode inputs; returns dict with staged tensors."""
        torch = self.torch
        paths = [map_path(p) for p in item['images']]
        drawing_path = item['drawing_path']
        drawing_img, load_ms = timed(torch, lambda: self.load_pil(drawing_path))

        def processor_stage():
            pixel_values, grid = self.process_single_image(drawing_img)
            drawing_grid = [int(x) for x in grid.reshape(-1).tolist()]
            grids, token_counts = [], []
            for path in paths:
                if path == drawing_path:
                    g = drawing_grid
                else:
                    g = cache.get_grid(path) if hasattr(cache, 'get_grid') else cache.get(path)[2]
                grids.append(g)
                token_counts.append(self.image_token_count(g))
            text = self.chat_text(item)
            segments = text.split(self.image_token)
            if len(segments) != len(paths) + 1:
                raise ValueError(f'image placeholder count {len(segments) - 1} != images {len(paths)}')
            expanded = segments[0]
            for seg, n in zip(segments[1:], token_counts):
                expanded += self.image_token * n + seg
            enc = self.processor.tokenizer(expanded, return_tensors='pt',
                                           add_special_tokens=False)
            return pixel_values, drawing_grid, grids, token_counts, enc['input_ids']

        try:
            (drawing_pixels, drawing_grid, grids, token_counts, input_ids_cpu), processor_ms = \
                timed(torch, processor_stage)
        finally:
            drawing_img.close()

        def transfer_stage():
            input_ids = input_ids_cpu.to(self.device)
            attention_mask = torch.ones_like(input_ids)
            mm_token_type_ids = (input_ids == self.image_token_id).to(torch.int32)
            image_grid_thw = torch.tensor(grids, dtype=torch.long, device=self.device)
            drawing_pixels_gpu = drawing_pixels.to(self.device)
            drawing_grid_gpu = torch.tensor([drawing_grid], dtype=torch.long, device=self.device)
            candidate = {}
            for path in paths:
                if path != drawing_path and path not in candidate:
                    embeds_cpu, deep_cpu, _, _ = cache.get(path)
                    candidate[path] = (embeds_cpu.to(self.device),
                                       [d.to(self.device) for d in deep_cpu])
            return input_ids, attention_mask, mm_token_type_ids, image_grid_thw, \
                drawing_pixels_gpu, drawing_grid_gpu, candidate

        moved, transfer_ms = timed(torch, transfer_stage)
        (input_ids, attention_mask, mm_token_type_ids, image_grid_thw,
         drawing_pixels_gpu, drawing_grid_gpu, candidate) = moved

        self.vision_timer.reset()

        def vision_stage():
            with torch.inference_mode():
                outputs = self.base.get_image_features(drawing_pixels_gpu, drawing_grid_gpu)
            return extract_image_embeds(
                outputs, torch,
                split_sizes=[self.image_token_count(drawing_grid)],
                expected_deepstack_layers=self.expected_deepstack_layers(),
                expected_hidden_dim=self.expected_hidden_dim())

        (drawing_embeds, drawing_deep), _vision_stage_ms = timed(torch, vision_stage)
        vision_ms = self.vision_timer.total_ms

        def assemble_stage():
            with torch.inference_mode():
                expected_layers = self.expected_deepstack_layers()
                hidden_dim = int(drawing_embeds.shape[1])
                embeds_list, deep_lists = [], None
                for index, path in enumerate(paths):
                    if path == drawing_path:
                        per_image_embeds = drawing_embeds
                        per_image_deep = drawing_deep
                    else:
                        per_image_embeds = candidate[path][0]
                        per_image_deep = candidate[path][1]
                    _validate_feature_tensor(
                        per_image_embeds, token_counts[index], hidden_dim,
                        f'image embeds for {path}')
                    embeds_list.append(per_image_embeds)
                    if expected_layers is None:
                        expected_layers = len(per_image_deep)
                    if len(per_image_deep) != expected_layers:
                        raise ValueError(
                            f'deepstack layer count {len(per_image_deep)} != '
                            f'expected {expected_layers} for {path}')
                    for k, tensor in enumerate(per_image_deep):
                        _validate_feature_tensor(
                            tensor, token_counts[index], hidden_dim,
                            f'deepstack layer {k} for {path}')
                    if deep_lists is None:
                        deep_lists = [[] for _ in per_image_deep]
                    for k, tensor in enumerate(per_image_deep):
                        deep_lists[k].append(tensor)
                image_embeds = torch.cat(embeds_list, dim=0)
                deepstack = [torch.cat(parts, dim=0) for parts in deep_lists]
                visual_pos_masks = (input_ids == self.image_token_id)
                if int(visual_pos_masks.sum().item()) != image_embeds.shape[0]:
                    raise ValueError('image token count does not match assembled embeds')
                inputs_embeds = self.embed_tokens(input_ids)
                inputs_embeds = inputs_embeds.masked_scatter(
                    visual_pos_masks.unsqueeze(-1).expand_as(inputs_embeds),
                    image_embeds.to(inputs_embeds.dtype))
                position_ids, rope_delta = self.call_get_rope_index(
                    input_ids, mm_token_type_ids, image_grid_thw, attention_mask)
            return inputs_embeds, visual_pos_masks, deepstack, position_ids, rope_delta, image_embeds

        assembled, assemble_ms = timed(torch, assemble_stage)
        inputs_embeds, visual_pos_masks, deepstack, position_ids, rope_delta, image_embeds = assembled
        # Candidate/drawing embedding tensors are copied into the assembled
        # tensors above; release the per-image GPU copies now.
        del candidate, drawing_embeds, drawing_deep, drawing_pixels_gpu, \
            drawing_grid_gpu, drawing_pixels, input_ids_cpu, assembled
        return {
            'input_ids': input_ids, 'attention_mask': attention_mask,
            'mm_token_type_ids': mm_token_type_ids, 'image_grid_thw': image_grid_thw,
            'inputs_embeds': inputs_embeds, 'visual_pos_masks': visual_pos_masks,
            'deepstack': deepstack, 'position_ids': position_ids,
            'rope_delta': rope_delta, 'image_embeds': image_embeds,
            'load_ms': load_ms, 'processor_ms': processor_ms,
            'transfer_ms': transfer_ms, 'vision_ms': vision_ms,
            'assemble_ms': assemble_ms,
        }

    def run_query_cache(self, item, task, cache, capture=False):
        torch = self.torch
        sync(torch)
        total_start = time.perf_counter()
        built = self.build_cache_inputs(item, cache)
        stage_ms = {k: built[k] for k in
                    ('load_ms', 'processor_ms', 'transfer_ms', 'vision_ms', 'assemble_ms')}
        prompt_tokens = int(built['input_ids'].shape[1])
        n_image_tokens = int(built['visual_pos_masks'].sum().item())
        rope_delta = built['rope_delta']

        def prefill():
            with torch.inference_mode():
                outputs = self.language_model(
                    inputs_embeds=built['inputs_embeds'],
                    attention_mask=built['attention_mask'],
                    position_ids=built['position_ids'],
                    visual_pos_masks=built['visual_pos_masks'],
                    deepstack_visual_embeds=built['deepstack'],
                    use_cache=True)
                logits = self.lm_head(outputs.last_hidden_state[:, -1:, :])
            return outputs.past_key_values, logits[:, -1, :]

        (past, first_logits), prefill_ms = timed(torch, prefill)
        extra = {}
        if capture:
            extra = {'input_ids': built['input_ids'].detach().cpu(),
                     'image_grid_thw': built['image_grid_thw'].detach().cpu(),
                     'first_logits': first_logits.detach().float().cpu(),
                     'image_embeds': built['image_embeds'].detach().float().cpu(),
                     'deepstack': [d.detach().float().cpu() for d in built['deepstack']],
                     'position_ids': built['position_ids'].detach().cpu()}
        # Assembled embeddings/deepstack are consumed by prefill; release
        # them before decode so only the KV cache stays resident.
        del built
        generated, raw, decode_ms, decode_steps = self.decode_loop(
            first_logits, past, prompt_tokens, rope_delta)
        sync(torch)
        total_ms = (time.perf_counter() - total_start) * 1000.0
        pred = parse_prediction(raw, TASK_ID[task])
        stage_sum = (stage_ms['load_ms'] + stage_ms['processor_ms']
                     + stage_ms['transfer_ms'] + stage_ms['vision_ms']
                     + stage_ms['assemble_ms'] + prefill_ms + decode_ms)
        row = {
            'id': item['id'], 'answer': item['answer'], 'pred': pred,
            'correct': int(pred == item['answer']), 'total_ms': total_ms,
            'load_ms': stage_ms['load_ms'], 'processor_ms': stage_ms['processor_ms'],
            'transfer_ms': stage_ms['transfer_ms'], 'vision_ms': stage_ms['vision_ms'],
            'assemble_ms': stage_ms['assemble_ms'], 'prefill_ms': prefill_ms,
            'prefill_total_ms': stage_ms['vision_ms'] + stage_ms['assemble_ms'] + prefill_ms,
            'decode_ms': decode_ms, 'overhead_ms': total_ms - stage_sum,
            'n_generated_tokens': len(generated), 'n_decode_steps': decode_steps,
            'n_image_tokens': n_image_tokens,
            'prompt_tokens': prompt_tokens,
            'first_token_id': generated[0] if generated else '',
        }
        pred_row = {'id': item['id'], 'pred': pred, 'raw': raw,
                    'generated_token_ids': generated}
        if capture:
            extra['generated'] = generated
        del past, first_logits
        return row, pred_row, extra

    def run_query(self, item, task, cache_mode, cache=None, capture=False):
        if cache_mode == 'nocache':
            return self.run_query_nocache(item, task, capture=capture)
        if cache is None:
            raise RuntimeError('cache mode requires a vision cache')
        return self.run_query_cache(item, task, cache, capture=capture)


def cache_paths(out_dir, condition):
    base = Path(out_dir) / 'qwen_cache'
    return base / f'{condition}_vision_cache.safetensors', base / f'{condition}_vision_cache.json'


def build_vision_cache(runner, condition, paths, out_dir, cost_log, batch_size, force=False):
    torch = runner.torch
    cache_file, meta_file = cache_paths(out_dir, condition)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    pool_sha = infercost.sha256_text('\n'.join(paths))
    if cache_file.exists() and meta_file.exists() and not force:
        meta = json.loads(meta_file.read_text())
        if meta.get('pool_sha256') == pool_sha and meta.get('revision') == runner.revision \
                and meta.get('adapter_sha256') == runner.adapter_sha256 \
                and meta.get('measure_version') == MEASURE_VERSION \
                and meta.get('deepstack_layout') == 'layer_major_concat':
            print(f'vision cache already built for {condition}, skip', flush=True)
            return cache_file, meta
    embeds_parts, deep_parts = [], None
    expected_layers = runner.expected_deepstack_layers()
    hidden_dim = None
    grids, offsets, token_counts = [], [0], []
    with record_run(cost_log, kind='infer_latency_qwen_cache_build', model_id=runner.model_id,
                    items=len(paths), batch_size=batch_size, precision='bf16', seed=13,
                    notes=f'condition={condition}; pool_sha256={pool_sha}') as run:
        loop_start = time.perf_counter()
        for start in range(0, len(paths), batch_size):
            batch = paths[start:start + batch_size]
            images = [runner.load_pil(p) for p in batch]
            try:
                processed = runner.image_processor(images=images, return_tensors='pt')
                grid = processed['image_grid_thw']
                pixel_values = processed['pixel_values']
                if isinstance(pixel_values, (list, tuple)):
                    pixel_values = torch.cat(list(pixel_values), dim=0)
            finally:
                for im in images:
                    im.close()
            pixel_values = pixel_values.to(runner.device)
            grid_list = [[int(x) for x in row] for row in grid.tolist()]
            counts = [runner.image_token_count(g) for g in grid_list]
            grid = grid.to(runner.device)
            with torch.inference_mode():
                outputs = runner.base.get_image_features(pixel_values, grid)
            embeds, deep = extract_image_embeds(
                outputs, torch, split_sizes=counts,
                expected_deepstack_layers=expected_layers,
                expected_hidden_dim=runner.expected_hidden_dim())
            if hidden_dim is None:
                hidden_dim = int(embeds.shape[1])
                if expected_layers is None:
                    expected_layers = len(deep)
            elif int(embeds.shape[1]) != hidden_dim or len(deep) != expected_layers:
                raise ValueError(
                    f'vision cache batch structure changed: hidden {embeds.shape[1]} '
                    f'vs {hidden_dim}, layers {len(deep)} vs {expected_layers}')
            embeds_parts.append(detach_cpu_tensor(embeds))
            if deep_parts is None:
                deep_parts = [[] for _ in deep]
            for k, tensor in enumerate(deep):
                deep_parts[k].append(detach_cpu_tensor(tensor))
            grids.extend(grid_list)
            token_counts.extend(counts)
            for c in counts:
                offsets.append(offsets[-1] + c)
            if (start // batch_size) % 20 == 0:
                print(f'cache build {condition}: {start}/{len(paths)}', flush=True)
        sync(torch)
        loop_seconds = time.perf_counter() - loop_start
        save_start = time.perf_counter()
        tensors = {'image_embeds_concat': torch.cat(embeds_parts, dim=0)}
        for k, parts in enumerate(deep_parts):
            tensors[f'deepstack_{k}_concat'] = torch.cat(parts, dim=0)
        try:
            from safetensors.torch import save_file
            save_file(tensors, str(cache_file), metadata={'format': 'pt'})
        except ImportError:
            cache_file = cache_file.with_suffix('.pt')
            torch.save(tensors, cache_file)
        save_seconds = time.perf_counter() - save_start
        meta = {
            'condition': condition, 'model_id': runner.model_id,
            'revision': runner.revision, 'adapter_sha256': runner.adapter_sha256,
            'paths': paths, 'offsets': offsets, 'grids': grids,
            'token_counts': token_counts, 'total_tokens': offsets[-1],
            'n_deepstack_layers': len(deep_parts), 'pool_sha256': pool_sha,
            'deepstack_layout': 'layer_major_concat', 'hidden_dim': hidden_dim,
            'measure_version': MEASURE_VERSION,
            'batch_size': batch_size, 'encode_loop_seconds': loop_seconds,
            'save_seconds': save_seconds,
            'peak_vram_allocated_gb': torch.cuda.max_memory_allocated() / 1e9,
            'peak_vram_reserved_gb': torch.cuda.max_memory_reserved() / 1e9,
            'file_bytes': cache_file.stat().st_size,
            'cache_file': cache_file.name,
        }
        run.notes = json.dumps({k: meta[k] for k in
                                ('condition', 'revision', 'total_tokens', 'batch_size',
                                 'encode_loop_seconds', 'save_seconds', 'file_bytes')})
    meta['total_seconds'] = run.record.wall_seconds
    meta['gpu_hours'] = run.record.gpu_hours
    meta_file.write_text(json.dumps(meta, indent=2) + '\n')
    print(f'vision cache built {condition}: {len(paths)} renders, '
          f"{meta['total_tokens']} tokens, {meta['file_bytes'] / 1e9:.2f} GB", flush=True)
    return cache_file, meta


def load_vision_cache(out_dir, condition, runner, expected_paths):
    cache_file, meta_file = cache_paths(out_dir, condition)
    if not meta_file.exists():
        raise RuntimeError(f'vision cache metadata not found: {meta_file}; run --build-cache first')
    meta = json.loads(meta_file.read_text())
    cache_file = cache_file.parent / meta.get('cache_file', cache_file.name)
    if not cache_file.exists():
        raise RuntimeError(f'vision cache file not found: {cache_file}')
    cache = QwenVisionCache(cache_file, meta_file)
    if cache.paths != list(expected_paths):
        raise ValueError('vision cache paths do not match the task render union')
    if meta.get('revision') != runner.revision or meta.get('adapter_sha256') != runner.adapter_sha256:
        raise ValueError('vision cache revision/adapter does not match the loaded model')
    if meta.get('deepstack_layout') not in (None, 'layer_major_concat'):
        raise ValueError(f"vision cache deepstack layout {meta.get('deepstack_layout')!r} "
                         'is not layer_major_concat; rebuild the cache')
    expected_layers = runner.expected_deepstack_layers()
    if expected_layers is not None and meta.get('n_deepstack_layers') != expected_layers:
        raise ValueError(
            f"vision cache has {meta.get('n_deepstack_layers')} deepstack layers, "
            f'model expects {expected_layers}; rebuild the cache')
    expected_hidden = runner.expected_hidden_dim()
    if expected_hidden is not None and meta.get('hidden_dim') not in (None, expected_hidden):
        raise ValueError(
            f"vision cache hidden dim {meta.get('hidden_dim')} != model {expected_hidden}; "
            'rebuild the cache')
    return cache


class OnTheFlyCache:
    """Cache-shaped adapter computing candidate embeddings per item."""

    def __init__(self, runner):
        self.runner = runner
        self._memo = {}

    def get(self, path):
        if path not in self._memo:
            img = self.runner.load_pil(path)
            try:
                embeds, deep, grid, n = self.runner.compute_image_embedding(img)
            finally:
                img.close()
            self._memo[path] = (detach_cpu_tensor(embeds),
                                detach_cpu_tensors(deep), grid, n)
        return self._memo[path]


def check_equivalence(runner, condition, items_by_task, tasks, limit, out_dir, cost_log, cache):
    torch = runner.torch
    rows = []
    cache_source = 'cache_file' if isinstance(cache, QwenVisionCache) else 'on_the_fly'
    total_items = sum(min(limit, len(items_by_task[t])) for t in tasks)
    with record_run(cost_log, kind='infer_latency_equivalence', model_id=runner.model_id,
                    items=total_items, batch_size=1, precision='bf16', seed=13,
                    notes=f'condition={condition}; cache_source={cache_source}'):
        for task in tasks:
            for item in items_by_task[task][:limit]:
                ref_row, ref_pred, ref = runner.run_query_nocache(item, task, capture=True)
                # Reference image embeds straight from the vision tower.
                inputs = runner.process_all_images(item)
                pixel_values = inputs['pixel_values'].to(runner.device)
                grid = inputs['image_grid_thw'].to(runner.device)
                with torch.inference_mode():
                    ref_outputs = runner.base.get_image_features(pixel_values, grid)
                ref_counts = [runner.image_token_count(g)
                              for g in inputs['image_grid_thw'].tolist()]
                ref_embeds, ref_deep = extract_image_embeds(
                    ref_outputs, torch, split_sizes=ref_counts,
                    expected_deepstack_layers=runner.expected_deepstack_layers(),
                    expected_hidden_dim=runner.expected_hidden_dim())
                ref_embeds_cpu = ref_embeds.detach().float().cpu()
                ref_deep_cpu = [d.detach().float().cpu() for d in ref_deep]
                del ref_outputs, ref_embeds, ref_deep, pixel_values, grid
                got_row, got_pred, got = runner.run_query_cache(item, task, cache, capture=True)
                if len(got['deepstack']) != len(ref_deep_cpu):
                    raise ValueError(
                        f"deepstack layer count cache {len(got['deepstack'])} != "
                        f'nocache {len(ref_deep_cpu)}')
                deepstack_diff = max(
                    (float((ref_layer - got_layer).abs().max().item())
                     for ref_layer, got_layer in zip(ref_deep_cpu, got['deepstack'])),
                    default=0.0)
                del ref_deep_cpu
                logits_diff = (ref['first_logits'] - got['first_logits']).abs()
                cosine = torch.nn.functional.cosine_similarity(
                    ref['first_logits'].reshape(-1), got['first_logits'].reshape(-1), dim=0)
                # Manual decode vs model.generate on the reference inputs.
                gen_inputs = {k: inputs[k].to(runner.device) for k in
                              ('input_ids', 'attention_mask', 'pixel_values', 'image_grid_thw',
                               'mm_token_type_ids') if k in inputs and inputs[k] is not None}
                if 'mm_token_type_ids' not in runner._forward_params:
                    gen_inputs.pop('mm_token_type_ids', None)
                with torch.inference_mode():
                    generated = runner.model.generate(
                        **gen_inputs, max_new_tokens=runner.max_new_tokens, do_sample=False)
                gen_tokens = generated[0, inputs['input_ids'].shape[1]:].tolist()
                del generated, gen_inputs, inputs
                rows.append({
                    'condition': condition, 'task': task, 'id': item['id'],
                    'input_ids_equal': int(torch.equal(ref['input_ids'], got['input_ids'])),
                    'grid_equal': int(torch.equal(ref['image_grid_thw'], got['image_grid_thw'])),
                    'image_embeds_max_abs_diff': float(
                        (ref_embeds_cpu - got['image_embeds']).abs().max().item()),
                    'deepstack_max_abs_diff': deepstack_diff,
                    'logits_max_abs_diff': float(logits_diff.max().item()),
                    'logits_cosine': float(cosine.item()),
                    'first_token_equal': int(ref['generated'][:1] == got['generated'][:1]),
                    'generated_equal': int(ref['generated'] == got['generated']),
                    'pred_equal': int(ref_pred['pred'] == got_pred['pred']),
                    'manual_vs_generate_equal': int(ref['generated'] == gen_tokens),
                    'nocache_pred': ref_pred['pred'], 'cache_pred': got_pred['pred'],
                    'nocache_total_ms': ref_row['total_ms'], 'cache_total_ms': got_row['total_ms'],
                })
                print(f"equivalence {task} {item['id']}: "
                      f"input_ids={rows[-1]['input_ids_equal']} gen={rows[-1]['generated_equal']} "
                      f"gen_vs_generate={rows[-1]['manual_vs_generate_equal']}", flush=True)
    eq_dir = Path(out_dir) / 'equivalence'
    eq_dir.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else []
    infercost.write_csv_atomic(eq_dir / f'{condition}_equivalence.csv', fields, rows)
    summary = {'condition': condition, 'cache_source': cache_source, 'n_items': len(rows),
               'attn_implementation': runner.attn_implementation,
               'adapter_smoke': getattr(runner, 'adapter_smoke', {}),
               'inference_mode': True,
               'prefill_logits': 'last_position_only (logits_to_keep=1 equivalent)'}
    for key in ('input_ids_equal', 'grid_equal', 'first_token_equal', 'generated_equal',
                'pred_equal', 'manual_vs_generate_equal'):
        summary[f'{key}_rate'] = sum(r[key] for r in rows) / len(rows) if rows else None
    summary['max_image_embeds_abs_diff'] = max((r['image_embeds_max_abs_diff'] for r in rows), default=None)
    summary['max_deepstack_abs_diff'] = max((r['deepstack_max_abs_diff'] for r in rows), default=None)
    summary['max_logits_abs_diff'] = max((r['logits_max_abs_diff'] for r in rows), default=None)
    (eq_dir / f'{condition}_equivalence_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    return summary


def block_dir(out_dir, condition, task, cache_mode, rep):
    return Path(out_dir) / 'blocks' / condition / task / cache_mode / f'rep{rep}'


def block_fingerprint(condition, revision, adapter_sha, task, cache_mode, rep,
                      limit, warmup, max_new_tokens, mem_trace=False):
    return infercost.config_fingerprint({
        'version': MEASURE_VERSION, 'condition': condition, 'task': task,
        'cache_mode': cache_mode, 'rep': rep, 'limit': limit, 'warmup': warmup,
        'model_id': MODEL_ID, 'revision': revision, 'adapter_sha256': adapter_sha,
        'max_new_tokens': max_new_tokens,
        'attn_implementation': ATTN_IMPLEMENTATION,
        'inference_mode': True,
        'prefill_logits': 'last_position_only',
        'mem_trace': bool(mem_trace),
    })


def mem_snapshot(torch, label, item_index=None, item_id=''):
    return {
        'label': label, 'item_index': item_index, 'id': item_id,
        'allocated_gb': torch.cuda.memory_allocated() / 1e9,
        'reserved_gb': torch.cuda.memory_reserved() / 1e9,
        'max_allocated_gb': torch.cuda.max_memory_allocated() / 1e9,
        'max_reserved_gb': torch.cuda.max_memory_reserved() / 1e9,
    }


def block_complete(directory, fingerprint, expected_n):
    summary_path = Path(directory) / 'summary.json'
    if not summary_path.exists():
        return False
    try:
        summary = json.loads(summary_path.read_text())
    except (ValueError, OSError):
        return False
    if summary.get('status') != 'complete' or summary.get('fingerprint') != fingerprint:
        return False
    rows = infercost.read_csv_rows(Path(directory) / 'per_query.csv')
    preds_path = Path(directory) / 'predictions.jsonl'
    preds = [l for l in preds_path.read_text().splitlines() if l.strip()] if preds_path.exists() else []
    return len(rows) == expected_n and len(preds) == expected_n


def measure_block(runner, condition, items, task, cache_mode, rep, out_dir,
                  cost_log, limit, warmup, idle_power, cache=None, mem_trace=False):
    torch = runner.torch
    measured = items[:limit] if limit else items
    expected_n = len(measured)
    fingerprint = block_fingerprint(condition, runner.revision, runner.adapter_sha256,
                                    task, cache_mode, rep, limit, warmup,
                                    runner.max_new_tokens, mem_trace=mem_trace)
    directory = block_dir(out_dir, condition, task, cache_mode, rep)
    if block_complete(directory, fingerprint, expected_n):
        print(f'skip complete block {condition} {task} {cache_mode} rep{rep}', flush=True)
        return json.loads((directory / 'summary.json').read_text())
    directory.mkdir(parents=True, exist_ok=True)

    warmup_n = min(warmup, expected_n)
    sync(torch)
    w_start = time.perf_counter()
    for item in measured[:warmup_n]:
        runner.run_query(item, task, cache_mode, cache)
    sync(torch)
    warmup_seconds = time.perf_counter() - w_start

    # Release allocator blocks cached during warmup so the measured pass
    # starts from a clean reserved state (outside the timed region; the
    # per-query loop itself never calls empty_cache).
    sync(torch)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline_allocated = torch.cuda.memory_allocated() / 1e9
    mem_trace_rows = []
    if mem_trace:
        mem_trace_rows.append(mem_snapshot(torch, 'block_start'))
    sampler = infercost.PowerSampler().start()
    rows, predictions = [], []
    summary = {}
    with record_run(cost_log, kind='infer_latency', model_id=runner.model_id,
                    items=expected_n, batch_size=1, precision='bf16', seed=13,
                    notes='') as run:
        pass_start = time.perf_counter()
        for index, item in enumerate(measured):
            row, pred_row, _ = runner.run_query(item, task, cache_mode, cache)
            row.update({'condition': condition, 'task': task, 'cache_mode': cache_mode,
                        'rep': rep, 'item_index': index})
            rows.append(row)
            predictions.append(pred_row)
            if mem_trace:
                mem_trace_rows.append(mem_snapshot(torch, 'after_query', index, item['id']))
            if (index + 1) % 100 == 0:
                print(f'{condition} {task} {cache_mode} rep{rep}: {index + 1}/{expected_n}',
                      flush=True)
        sync(torch)
        pass_wall = time.perf_counter() - pass_start
        samples = sampler.stop()
        peak_allocated = torch.cuda.max_memory_allocated() / 1e9
        peak_reserved = torch.cuda.max_memory_reserved() / 1e9
        lat = infercost.summarize_latencies([r['total_ms'] for r in rows], pass_wall)
        metrics = score(measured, predictions, TASK_ID[task])
        energy = infercost.energy_per_query(samples, expected_n, idle_power, pass_wall)
        smoke = getattr(runner, 'adapter_smoke', {}) or {}
        rel_samples = [(t - samples[0][0], p) for t, p in samples] if samples else []
        summary = {
            'condition': condition, 'task': task, 'cache_mode': cache_mode,
            'rep': rep, 'status': 'complete', 'n_items': expected_n,
            'accuracy_all': metrics['accuracy_all'],
            'accuracy_answered': metrics['accuracy_answered'],
            'answer_rate': metrics['answer_rate'],
            **lat,
            'peak_vram_allocated_gb': peak_allocated,
            'peak_vram_reserved_gb': peak_reserved,
            'baseline_vram_allocated_gb': baseline_allocated,
            **energy,
            'idle_power_watts': idle_power, 'power_method': sampler.method,
            'warmup_n': warmup_n, 'warmup_seconds': warmup_seconds,
            'gpu_name': runner.gpu_name, 'model_id': runner.model_id,
            'revision': runner.revision, 'adapter_sha256': runner.adapter_sha256,
            'adapter_modules_expected': smoke.get('adapter_modules_expected', ''),
            'adapter_modules_matched': smoke.get('adapter_modules_matched', ''),
            'adapter_b_norm_median': smoke.get('adapter_b_norm_median', ''),
            'probe_logit_max_abs_diff': smoke.get('probe_logit_max_abs_diff', ''),
            'adapter_smoke_pass': smoke.get('adapter_smoke_pass', ''),
            'cache_file_bytes': (cache.meta.get('file_bytes') if isinstance(cache, QwenVisionCache) else ''),
            'limit': limit, 'seed': 13, 'max_new_tokens': runner.max_new_tokens,
            'attn_implementation': runner.attn_implementation,
            'mem_trace': int(bool(mem_trace)),
            'mem_trace_growth_gb': (
                mem_trace_rows[-1]['allocated_gb'] - mem_trace_rows[0]['allocated_gb']
                if mem_trace and len(mem_trace_rows) > 1 else ''),
            'fingerprint': fingerprint,
        }
        for stage in ('load', 'processor', 'transfer', 'vision', 'assemble',
                      'prefill', 'decode', 'overhead'):
            summary[f'{stage}_mean_ms'] = sum(r[f'{stage}_ms'] for r in rows) / len(rows)
        summary['mean_generated_tokens'] = sum(r['n_generated_tokens'] for r in rows) / len(rows)
        summary['mean_image_tokens'] = sum(r['n_image_tokens'] for r in rows) / len(rows)
        run.notes = json.dumps({k: summary[k] for k in
                                ('condition', 'task', 'cache_mode', 'rep', 'accuracy_all',
                                 'answer_rate', 'latency_mean_ms', 'latency_p50_ms',
                                 'latency_p95_ms', 'throughput_qps',
                                 'energy_j_per_query_gross', 'peak_vram_reserved_gb',
                                 'attn_implementation', 'adapter_smoke_pass',
                                 'probe_logit_max_abs_diff', 'fingerprint')})
    infercost.write_csv_atomic(directory / 'per_query.csv', PER_QUERY_FIELDS, rows)
    (directory / 'predictions.jsonl').write_text(
        ''.join(json.dumps(r) + '\n' for r in predictions))
    metrics['metadata'] = {k: summary[k] for k in
                           ('condition', 'task', 'cache_mode', 'rep', 'model_id',
                            'revision', 'adapter_sha256', 'adapter_smoke_pass',
                            'probe_logit_max_abs_diff', 'max_new_tokens',
                            'attn_implementation', 'fingerprint')}
    metrics['metadata']['inference_mode'] = True
    metrics['metadata']['prefill_logits'] = 'last_position_only (logits_to_keep=1 equivalent)'
    (directory / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    infercost.write_csv_atomic(directory / 'power_samples.csv',
                               ['t_seconds', 'power_watts'],
                               [{'t_seconds': t, 'power_watts': p} for t, p in rel_samples])
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    infercost.write_csv_atomic(directory / 'summary.csv', SUMMARY_FIELDS, [summary])
    if mem_trace:
        infercost.write_csv_atomic(
            directory / 'mem_trace.csv',
            ['label', 'item_index', 'id', 'allocated_gb', 'reserved_gb',
             'max_allocated_gb', 'max_reserved_gb'], mem_trace_rows)
        print(f"mem-trace {condition} {task} {cache_mode} rep{rep}: "
              f"allocated {mem_trace_rows[0]['allocated_gb']:.3f} -> "
              f"{mem_trace_rows[-1]['allocated_gb']:.3f} GB "
              f"(growth {summary['mem_trace_growth_gb']:.3f} GB)", flush=True)
    print(f"{condition} {task} {cache_mode} rep{rep}: acc={summary['accuracy_all']:.4f} "
          f"mean={summary['latency_mean_ms']:.1f}ms p95={summary['latency_p95_ms']:.1f}ms "
          f"qps={summary['throughput_qps']:.3f}", flush=True)
    return summary


def write_aggregate(out_dir):
    summaries = []
    for path in sorted(Path(out_dir).glob('blocks/*/*/*/rep*/summary.json')):
        try:
            summaries.append(json.loads(path.read_text()))
        except (ValueError, OSError):
            continue
    if summaries:
        infercost.write_csv_atomic(Path(out_dir) / 'infer_cost_summary.csv',
                                   SUMMARY_FIELDS, summaries)
    prep = []
    for path in sorted(Path(out_dir).glob('qwen_cache/*_vision_cache.json')):
        try:
            meta = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
        prep.append({'kind': 'qwen_vision_cache_build', 'condition': meta.get('condition'),
                     'items': len(meta.get('paths', [])), 'batch_size': meta.get('batch_size'),
                     'total_seconds': meta.get('total_seconds'), 'gpu_hours': meta.get('gpu_hours'),
                     'peak_vram_allocated_gb': meta.get('peak_vram_allocated_gb'),
                     'peak_vram_reserved_gb': meta.get('peak_vram_reserved_gb')})
    if prep:
        infercost.write_csv_atomic(
            Path(out_dir) / 'infer_cost_preparation.csv',
            ['kind', 'condition', 'items', 'batch_size', 'total_seconds', 'gpu_hours',
             'peak_vram_allocated_gb', 'peak_vram_reserved_gb'], prep)
    return summaries


def make_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path('configs/infer_cost.yaml'))
    p.add_argument('--condition', required=True, choices=('qwen_zs', 'qwen_ft'))
    p.add_argument('--task', default='task1,task1_dim,task2')
    p.add_argument('--cache-mode', default='nocache,cache')
    p.add_argument('--reps', type=int, default=None)
    p.add_argument('--warmup', type=int, default=None)
    p.add_argument('--limit', type=int, default=None, help='pilot: first N items per task')
    p.add_argument('--out-dir', type=Path, default=Path('results/infer_cost'))
    p.add_argument('--items-dir', type=Path, default=None)
    p.add_argument('--adapter', type=Path, default=None)
    p.add_argument('--expected-adapter-sha256', default=None,
                   help='required for qwen_ft: SHA-256 of adapter_model.safetensors '
                        '(default: config expected_adapter_sha256)')
    p.add_argument('--revision', default=None)
    p.add_argument('--max-new-tokens', type=int, default=None)
    p.add_argument('--cost-log', type=Path, default=None)
    p.add_argument('--build-cache', action='store_true')
    p.add_argument('--cache-batch-size', type=int, default=None)
    p.add_argument('--force', action='store_true')
    p.add_argument('--check-equivalence', action='store_true')
    p.add_argument('--mem-trace', action='store_true',
                   help='record allocated/reserved VRAM at block start and after '
                        'each query into mem_trace.csv (pilot memory diagnosis)')
    return p


def main():
    args = make_parser().parse_args()
    config = infercost.load_simple_yaml(args.config)
    spec = config['conditions'][args.condition]
    if spec.get('kind') != 'qwen':
        raise ValueError(f'{args.condition} is not a Qwen condition')
    tasks = parse_csv_list(args.task, TASKS, 'task')
    cache_modes = parse_csv_list(args.cache_mode, ('nocache', 'cache'), 'cache-mode')
    reps = args.reps if args.reps is not None else int(config['reps'])
    warmup = args.warmup if args.warmup is not None else int(config['warmup'])
    max_new_tokens = args.max_new_tokens or int(config['max_new_tokens'])
    if reps < 1 or warmup < 0 or (args.limit is not None and args.limit < 1):
        raise ValueError('reps >= 1, warmup >= 0, limit >= 1 required')
    items_dir = args.items_dir or Path(config['items_dir'])
    items_by_task = {t: load_items(items_dir / f'{t}_items.json', TASK_ID[t]) for t in TASKS}
    paths = pool_paths(items_by_task)
    expected_pool = int(config.get('pool_expected_size') or len(paths))
    if len(paths) != expected_pool:
        raise ValueError(f'pool union is {len(paths)}, expected {expected_pool}')
    adapter_path = args.adapter or (Path(spec['adapter_path']) if spec.get('adapter_path') else None)
    if args.condition == 'qwen_ft' and not adapter_path:
        raise ValueError('qwen_ft requires an adapter path')
    if args.condition == 'qwen_zs':
        adapter_path = None
    revision = args.revision or spec['revision']
    cost_log = args.cost_log or (args.out_dir / 'costs.jsonl')
    args.out_dir.mkdir(parents=True, exist_ok=True)

    runner = QwenRunner(spec, adapter_path, revision, cost_log, max_new_tokens,
                        probe_item=items_by_task['task1'][0],
                        expected_adapter_sha256=(args.expected_adapter_sha256
                                                 or spec.get('expected_adapter_sha256')))
    try:
        if args.build_cache:
            build_vision_cache(runner, args.condition, paths, args.out_dir, cost_log,
                               args.cache_batch_size or int(config['qwen_cache_batch_size']),
                               force=args.force)
            write_aggregate(args.out_dir)
            return
        cache = None
        if 'cache' in cache_modes or args.check_equivalence:
            try:
                cache = load_vision_cache(args.out_dir, args.condition, runner, paths)
            except RuntimeError:
                if not args.check_equivalence:
                    raise
                print('vision cache file not found; equivalence will compute '
                      'candidate embeddings on the fly', flush=True)
                cache = OnTheFlyCache(runner)
        if args.check_equivalence:
            check_equivalence(runner, args.condition, items_by_task, tasks,
                              args.limit or 5, args.out_dir, cost_log, cache)
            return
        idle_power, idle_method = infercost.measure_idle_power(
            seconds=float(config.get('idle_power_seconds') or 5.0),
            interval_seconds=float(config.get('power_interval_seconds') or 0.05))
        print(f'idle power: {idle_power} W (method={idle_method})', flush=True)
        for rep in range(1, reps + 1):
            for cache_mode in cache_modes:
                for task in tasks:
                    measure_block(runner, args.condition, items_by_task[task], task,
                                  cache_mode, rep, args.out_dir, cost_log, args.limit,
                                  warmup, idle_power, cache, mem_trace=args.mem_trace)
        summaries = write_aggregate(args.out_dir)
        print(f'aggregate: {len(summaries)} blocks in {args.out_dir}/infer_cost_summary.csv')
    finally:
        runner.vision_timer.close()


if __name__ == '__main__':
    main()
