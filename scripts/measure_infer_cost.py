#!/usr/bin/env python3
"""Measure encoder inference cost (latency / VRAM / energy) per query.

Conditions: SigLIP 2 / EmbeddingGemma 2, frozen or partially updated,
each with its trained common head (seed 0). Two cache modes:

- nocache: every query loads and encodes all of its images end to end.
- cache: candidate-render features are precomputed once (pool of the
  2,555 renders referenced by the three tasks) and kept GPU-resident;
  a query encodes only its drawing and gathers candidate features.

Batch size is 1 query. Images inside one query are encoded in a single
forward (2 images for Task 1/1-dim, 5 for Task 2), mirroring the single
multi-image forward of the Qwen conditions. Timing uses
torch.cuda.synchronize() around every stage boundary. Model load, pool
build/load, and union extraction are timed and cost-recorded separately
from per-query inference. See docs/INFER_COST_PLAN.md.

GPU-only imports (torch, PIL, transformers, sentence_transformers) happen
inside functions so this module imports on a CPU-only machine.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from bluecad_cost import infercost
from bluecad_cost.costlog import CostRecord, append_cost_record
from bluecad_cost.head import predict
from bluecad_cost.itemmap import load_items
from bluecad_cost.runwrap import record_run
from bluecad_cost.scoring import score

MEASURE_VERSION = 1
TASKS = ('task1', 'task1_dim', 'task2')
TASK_ID = {'task1': '1', 'task1_dim': '1', 'task2': '2'}
PER_QUERY_FIELDS = [
    'condition', 'task', 'cache_mode', 'rep', 'item_index', 'id', 'answer',
    'pred', 'correct', 'total_ms', 'load_ms', 'preprocess_ms', 'encode_ms',
    'cache_lookup_ms', 'head_ms', 'overhead_ms', 'score', 'score_a',
    'score_b', 'score_c', 'score_d', 'n_images_encoded', 'image_batch_size',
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
    'load_mean_ms', 'preprocess_mean_ms', 'encode_mean_ms',
    'cache_lookup_mean_ms', 'head_mean_ms', 'overhead_mean_ms',
    'gpu_name', 'model_id', 'encoder_revision', 'head_revision',
    'pool_size', 'pool_sha256', 'limit', 'seed', 'threshold',
    'threshold_policy', 'fingerprint',
]


def parse_csv_list(text, allowed, what):
    values = [v.strip() for v in str(text).split(',') if v.strip()]
    if not values or len(set(values)) != len(values) or any(v not in allowed for v in values):
        raise ValueError(f'invalid {what}: {text!r} (allowed: {allowed})')
    return values


def local_dir_revision(path):
    """Same local-sha256 scheme as scripts/extract_features.py."""
    digest = hashlib.sha256()
    for p in sorted(q for q in Path(path).rglob('*') if q.is_file()):
        digest.update(str(p.relative_to(path)).encode())
        with p.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
    return 'local-sha256:' + digest.hexdigest()


def encoder_revision_field(source, spec):
    path = Path(source)
    if path.is_dir():
        return local_dir_revision(path)
    from huggingface_hub import HfApi
    sha = HfApi().model_info(source).sha
    if not sha:
        raise RuntimeError(f'could not resolve revision for {source}')
    return sha


def load_head_artifact(head_path):
    import torch
    artifact = torch.load(head_path, map_location='cpu', weights_only=True)
    required = {'weight', 'bias', 'mean', 'scale', 'threshold', 'encoder_id', 'revision'}
    missing = required - set(artifact)
    if missing:
        raise ValueError(f'head artifact missing keys: {sorted(missing)}')
    return artifact


def validate_head(artifact, revision_field, spec, seed):
    if str(artifact['revision']) != revision_field:
        raise ValueError(
            f"head revision {artifact['revision']!r} != encoder revision "
            f"{revision_field!r}; refusing to measure a mismatched pair")
    if int(artifact.get('seed', -1)) != int(seed):
        raise ValueError(f"head seed {artifact.get('seed')} != expected seed {seed}")
    return {
        'head_revision': str(artifact['revision']),
        'head_encoder_id': str(artifact['encoder_id']),
        'threshold': float(artifact['threshold']),
        'threshold_policy': str(artifact.get('threshold_policy', '')),
    }


def sync(torch):
    torch.cuda.synchronize()


def timed(torch, fn):
    """Run fn() between CUDA synchronizations; return (result, ms)."""
    sync(torch)
    start = time.perf_counter()
    result = fn()
    sync(torch)
    return result, (time.perf_counter() - start) * 1000.0


class EncoderRunner:
    """Loaded encoder + head with per-stage timed query execution."""

    def __init__(self, spec, source, head_path, cost_log, seed):
        import torch
        self.torch = torch
        self.spec = spec
        self.source = source
        self.encoder = spec['encoder']
        self.model_id = spec['model_id']
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('A BF16-capable CUDA GPU is required')
        self.gpu_name = torch.cuda.get_device_name(0)
        self.revision_field = encoder_revision_field(source, spec)
        artifact = load_head_artifact(head_path)
        self.head_meta = validate_head(artifact, self.revision_field, spec, seed)

        sync(torch)
        torch.cuda.reset_peak_memory_stats()
        load_start = time.perf_counter()
        self.processor = None
        processor_seconds = None
        if self.encoder == 'siglip2':
            from transformers import AutoModel, AutoProcessor
            kwargs = {'torch_dtype': torch.bfloat16}
            if not Path(source).is_dir():
                kwargs['revision'] = spec['revision']
            self.model, encoder_seconds = timed(
                torch, lambda: AutoModel.from_pretrained(source, **kwargs).eval().cuda())
            encoder_seconds /= 1000.0
            self.processor, processor_seconds = timed(
                torch, lambda: AutoProcessor.from_pretrained(
                    source, **({} if Path(source).is_dir() else {'revision': spec['revision']})))
            processor_seconds /= 1000.0
        elif self.encoder == 'embeddinggemma2':
            from sentence_transformers import SentenceTransformer
            kwargs = {'device': 'cuda', 'model_kwargs': {'torch_dtype': torch.bfloat16}}
            if not Path(source).is_dir():
                kwargs['revision'] = spec['revision']
            self.model, encoder_seconds = timed(torch, lambda: SentenceTransformer(source, **kwargs))
            encoder_seconds /= 1000.0
            self.model.eval()
        else:
            raise ValueError(f"unknown encoder: {self.encoder}")

        def build_head():
            head = torch.nn.Linear(artifact['weight'].shape[1], 1).cuda()
            head.weight.data.copy_(artifact['weight'].cuda())
            head.bias.data.copy_(artifact['bias'].cuda())
            head.eval()
            return head, artifact['mean'].cuda(), artifact['scale'].cuda()

        (self.head, self.mean, self.scale), head_seconds = timed(torch, build_head)
        head_seconds /= 1000.0
        sync(torch)
        total_load = time.perf_counter() - load_start
        self.load_breakdown = {
            'encoder_load_seconds': encoder_seconds,
            'processor_load_seconds': processor_seconds,
            'head_load_seconds': head_seconds,
            'total_load_seconds': total_load,
            'vram_allocated_after_load_gb': torch.cuda.max_memory_allocated() / 1e9,
            'vram_reserved_after_load_gb': torch.cuda.max_memory_reserved() / 1e9,
            'encoder_revision': self.revision_field,
            **self.head_meta,
        }
        append_cost_record(cost_log, CostRecord(
            run_id=f'infercost-load-{int(time.time())}', kind='infer_latency_model_load',
            model_id=self.model_id, items=0, wall_seconds=total_load,
            gpu_name=self.gpu_name, gpu_hours=total_load / 3600.0,
            peak_vram_gb=self.load_breakdown['vram_allocated_after_load_gb'],
            batch_size=1, precision='bf16', seed=seed,
            notes=json.dumps(self.load_breakdown)))

    # -- image encoding -------------------------------------------------
    def _load_images(self, paths):
        from PIL import Image
        images = []
        try:
            for p in paths:
                with Image.open(p) as im:
                    images.append(im.convert('RGB'))
            return images
        except Exception:
            for im in images:
                im.close()
            raise

    def _preprocess(self, images):
        torch = self.torch
        if self.encoder == 'siglip2':
            inputs = self.processor(images=images, return_tensors='pt').to('cuda')
            return {k: (v.to(torch.bfloat16) if v.is_floating_point() else v)
                    for k, v in inputs.items()}
        from sentence_transformers.util import batch_to_device
        return batch_to_device(self.model.tokenize(images), 'cuda')

    def _encode_preprocessed(self, inputs):
        torch = self.torch
        with torch.inference_mode():
            if self.encoder == 'siglip2':
                emb = self.model.get_image_features(**inputs)
                if not isinstance(emb, torch.Tensor):
                    emb = emb.pooler_output
            else:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    emb = self.model(inputs)['sentence_embedding']
            emb = torch.nn.functional.normalize(emb.float(), dim=-1)
        if not torch.isfinite(emb).all() or emb.shape[-1] != 768:
            raise ValueError(f'invalid embeddings shape {tuple(emb.shape)}')
        return emb

    def encode_query(self, paths):
        """Encode one query's images with per-stage timing (ms)."""
        torch = self.torch
        images, load_ms = timed(torch, lambda: self._load_images(paths))
        try:
            inputs, preprocess_ms = timed(torch, lambda: self._preprocess(images))
            emb, encode_ms = timed(torch, lambda: self._encode_preprocessed(inputs))
        finally:
            for im in images:
                im.close()
        return emb, {'load_ms': load_ms, 'preprocess_ms': preprocess_ms, 'encode_ms': encode_ms}

    def encode_batch(self, paths):
        """Encode a batch for pool/union builds (no per-stage sync)."""
        images = self._load_images(paths)
        try:
            inputs = self._preprocess(images)
            return self._encode_preprocessed(inputs)
        finally:
            for im in images:
                im.close()

    # -- prediction -----------------------------------------------------
    def predict(self, d_feat, r_feat, task):
        torch = self.torch

        def run():
            scores = predict(self.head, self.mean, self.scale, d_feat, r_feat).cpu().tolist()
            if task == 'task2':
                pred = 'ABCD'[max(range(4), key=lambda i: scores[i])]
            else:
                pred = 'yes' if scores[0] >= self.head_meta['threshold'] else 'no'
            return scores, pred

        (scores, pred), head_ms = timed(torch, run)
        return scores, pred, head_ms

    def run_query(self, item, task, cache_mode, pool_gpu=None, pool_index=None):
        torch = self.torch
        renders = [item['render_path']] if task != 'task2' else item['render_paths']
        sync(torch)
        total_start = time.perf_counter()
        cache_lookup_ms = 0.0
        if cache_mode == 'nocache':
            paths = [item['drawing_path']] + renders
            emb, stages = self.encode_query(paths)
            d_feat, r_feat = emb[0:1], emb[1:]
            n_encoded = len(paths)
        else:
            if pool_gpu is None or pool_index is None:
                raise RuntimeError('cache mode requires a loaded pool')
            emb, stages = self.encode_query([item['drawing_path']])
            d_feat = emb[0:1]

            def lookup():
                idx = torch.tensor([pool_index[p] for p in renders], device='cuda')
                return pool_gpu[idx]

            r_feat, cache_lookup_ms = timed(torch, lookup)
            n_encoded = 1
        if task == 'task2':
            d_feat = d_feat.expand(len(renders), -1)
        scores, pred, head_ms = self.predict(d_feat, r_feat, task)
        sync(torch)
        total_ms = (time.perf_counter() - total_start) * 1000.0
        stage_sum = stages['load_ms'] + stages['preprocess_ms'] + stages['encode_ms'] \
            + cache_lookup_ms + head_ms
        row = {
            'id': item['id'], 'answer': item['answer'], 'pred': pred,
            'correct': int(pred == item['answer']), 'total_ms': total_ms,
            'load_ms': stages['load_ms'], 'preprocess_ms': stages['preprocess_ms'],
            'encode_ms': stages['encode_ms'], 'cache_lookup_ms': cache_lookup_ms,
            'head_ms': head_ms, 'overhead_ms': total_ms - stage_sum,
            'score': scores[0] if task != 'task2' else '',
            'score_a': scores[0] if task == 'task2' else '',
            'score_b': scores[1] if task == 'task2' else '',
            'score_c': scores[2] if task == 'task2' else '',
            'score_d': scores[3] if task == 'task2' else '',
            'n_images_encoded': n_encoded, 'image_batch_size': n_encoded,
        }
        return row, {'id': item['id'], 'pred': pred, 'scores': scores}


def pool_paths(items_by_task):
    paths = set()
    for task, items in items_by_task.items():
        for item in items:
            paths.update([item['render_path']] if task != 'task2' else item['render_paths'])
    return sorted(paths)


def block_dir(out_dir, condition, task, cache_mode, rep):
    return Path(out_dir) / 'blocks' / condition / task / cache_mode / f'rep{rep}'


def block_fingerprint(condition, spec, runner_meta, task, cache_mode, rep,
                      limit, warmup, pool_sha):
    return infercost.config_fingerprint({
        'version': MEASURE_VERSION, 'condition': condition, 'task': task,
        'cache_mode': cache_mode, 'rep': rep, 'limit': limit, 'warmup': warmup,
        'model_id': spec['model_id'], 'encoder_revision': runner_meta['encoder_revision'],
        'head_revision': runner_meta['head_revision'], 'pool_sha256': pool_sha,
    })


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
    preds = [l for l in (Path(directory) / 'predictions.jsonl').read_text().splitlines() if l.strip()] \
        if (Path(directory) / 'predictions.jsonl').exists() else []
    return len(rows) == expected_n and len(preds) == expected_n


def measure_block(runner, condition, spec, items, task, cache_mode, rep,
                  out_dir, cost_log, limit, warmup, idle_power, power_method_idle,
                  pool_gpu=None, pool_index=None, pool_sha=None, pool_size=None):
    torch = runner.torch
    measured = items[:limit] if limit else items
    expected_n = len(measured)
    fingerprint = block_fingerprint(condition, spec, runner.load_breakdown, task,
                                    cache_mode, rep, limit, warmup, pool_sha)
    directory = block_dir(out_dir, condition, task, cache_mode, rep)
    if block_complete(directory, fingerprint, expected_n):
        print(f'skip complete block {condition} {task} {cache_mode} rep{rep}', flush=True)
        return json.loads((directory / 'summary.json').read_text())
    directory.mkdir(parents=True, exist_ok=True)

    warmup_n = min(warmup, expected_n)
    sync(torch)
    w_start = time.perf_counter()
    for item in measured[:warmup_n]:
        runner.run_query(item, task, cache_mode, pool_gpu, pool_index)
    sync(torch)
    warmup_seconds = time.perf_counter() - w_start

    sync(torch)
    torch.cuda.reset_peak_memory_stats()
    baseline_allocated = torch.cuda.memory_allocated() / 1e9
    sampler = infercost.PowerSampler().start()
    rows, predictions = [], []
    summary = {}
    with record_run(cost_log, kind='infer_latency', model_id=runner.model_id,
                    items=expected_n, batch_size=1, precision='bf16', seed=0,
                    notes='') as run:
        pass_start = time.perf_counter()
        for index, item in enumerate(measured):
            row, pred_row = runner.run_query(item, task, cache_mode, pool_gpu, pool_index)
            row.update({'condition': condition, 'task': task, 'cache_mode': cache_mode,
                        'rep': rep, 'item_index': index})
            rows.append(row)
            predictions.append(pred_row)
        sync(torch)
        pass_wall = time.perf_counter() - pass_start
        samples = sampler.stop()
        peak_allocated = torch.cuda.max_memory_allocated() / 1e9
        peak_reserved = torch.cuda.max_memory_reserved() / 1e9
        lat = infercost.summarize_latencies([r['total_ms'] for r in rows], pass_wall)
        metrics = score(measured, predictions, TASK_ID[task])
        energy = infercost.energy_per_query(samples, expected_n, idle_power, pass_wall)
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
            'encoder_revision': runner.revision_field,
            'head_revision': runner.head_meta['head_revision'],
            'pool_size': pool_size if cache_mode == 'cache' else '',
            'pool_sha256': pool_sha if cache_mode == 'cache' else '',
            'limit': limit, 'seed': 0,
            'threshold': runner.head_meta['threshold'],
            'threshold_policy': runner.head_meta['threshold_policy'],
            'fingerprint': fingerprint,
        }
        for stage in ('load', 'preprocess', 'encode', 'cache_lookup', 'head', 'overhead'):
            summary[f'{stage}_mean_ms'] = sum(r[f'{stage}_ms'] for r in rows) / len(rows)
        run.notes = json.dumps({k: summary[k] for k in
                                ('condition', 'task', 'cache_mode', 'rep', 'accuracy_all',
                                 'latency_mean_ms', 'latency_p50_ms', 'latency_p95_ms',
                                 'throughput_qps', 'energy_j_per_query_gross',
                                 'peak_vram_reserved_gb', 'fingerprint')})
    infercost.write_csv_atomic(directory / 'per_query.csv', PER_QUERY_FIELDS, rows)
    (directory / 'predictions.jsonl').write_text(
        ''.join(json.dumps(r) + '\n' for r in predictions))
    metrics['metadata'] = {k: summary[k] for k in
                           ('condition', 'task', 'cache_mode', 'rep', 'model_id',
                            'encoder_revision', 'head_revision', 'threshold',
                            'threshold_policy', 'fingerprint')}
    (directory / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    infercost.write_csv_atomic(directory / 'power_samples.csv',
                               ['t_seconds', 'power_watts'],
                               [{'t_seconds': t, 'power_watts': p} for t, p in rel_samples])
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    infercost.write_csv_atomic(directory / 'summary.csv', SUMMARY_FIELDS, [summary])
    print(f"{condition} {task} {cache_mode} rep{rep}: acc={summary['accuracy_all']:.4f} "
          f"mean={summary['latency_mean_ms']:.2f}ms p95={summary['latency_p95_ms']:.2f}ms "
          f"qps={summary['throughput_qps']:.2f}", flush=True)
    return summary


def build_pool(runner, condition, paths, out_dir, cost_log, batch_size, force=False):
    import numpy as np
    torch = runner.torch
    pool_dir = Path(out_dir) / 'pool'
    pool_dir.mkdir(parents=True, exist_ok=True)
    npz_path = pool_dir / f'{condition}_pool.npz'
    meta_path = pool_dir / f'{condition}_pool.json'
    pool_sha = infercost.sha256_text('\n'.join(paths))
    if npz_path.exists() and meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text())
        if meta.get('pool_sha256') == pool_sha and \
                meta.get('encoder_revision') == runner.revision_field:
            print(f'pool already built for {condition}, skip', flush=True)
            return npz_path, meta
    features = []
    with record_run(cost_log, kind='infer_latency_pool_build', model_id=runner.model_id,
                    items=len(paths), batch_size=batch_size, precision='bf16', seed=0,
                    notes=f'condition={condition}; pool_sha256={pool_sha}') as run:
        loop_start = time.perf_counter()
        for start in range(0, len(paths), batch_size):
            emb = runner.encode_batch(paths[start:start + batch_size])
            features.append(emb.cpu().numpy())
        sync(torch)
        loop_seconds = time.perf_counter() - loop_start
        save_start = time.perf_counter()
        np.savez(npz_path, image_ids=np.array(paths),
                 features=np.concatenate(features), model_id=runner.model_id,
                 revision=runner.revision_field)
        save_seconds = time.perf_counter() - save_start
        meta = {
            'condition': condition, 'model_id': runner.model_id,
            'encoder_revision': runner.revision_field, 'pool_size': len(paths),
            'pool_sha256': pool_sha, 'batch_size': batch_size,
            'encode_loop_seconds': loop_seconds, 'save_seconds': save_seconds,
            'peak_vram_allocated_gb': torch.cuda.max_memory_allocated() / 1e9,
            'peak_vram_reserved_gb': torch.cuda.max_memory_reserved() / 1e9,
            'file_bytes': npz_path.stat().st_size,
        }
        run.notes = json.dumps(meta)
    meta['total_seconds'] = run.record.wall_seconds
    meta['gpu_hours'] = run.record.gpu_hours
    meta_path.write_text(json.dumps(meta, indent=2) + '\n')
    print(f'pool built {condition}: {len(paths)} renders, {loop_seconds:.1f}s encode', flush=True)
    return npz_path, meta


def load_pool(npz_path, expected_paths, revision_field, cost_log, model_id):
    import numpy as np
    import torch
    start = time.perf_counter()
    data = np.load(npz_path, allow_pickle=False)
    ids = [str(x) for x in data['image_ids']]
    if ids != list(expected_paths):
        raise ValueError('pool image order does not match the task render union')
    if str(data['revision']) != revision_field:
        raise ValueError('pool revision does not match encoder revision')
    cpu_tensor = torch.as_tensor(data['features'])
    load_seconds = time.perf_counter() - start
    append_cost_record(cost_log, CostRecord(
        run_id=f'infercost-poolload-{int(time.time())}', kind='infer_latency_pool_load',
        model_id=model_id, items=len(ids), wall_seconds=load_seconds,
        gpu_name=torch.cuda.get_device_name(0), gpu_hours=load_seconds / 3600.0,
        batch_size=None, precision='fp32', seed=0,
        notes=json.dumps({'pool_file': str(npz_path), 'tensor_bytes': cpu_tensor.numel() * 4})))
    return cpu_tensor, {p: i for i, p in enumerate(ids)}, load_seconds


def extract_union(runner, condition, images_manifest, out_dir, cost_log, batch_size, force=False):
    import numpy as np
    torch = runner.torch
    rows = [json.loads(l) for l in Path(images_manifest).read_text().splitlines() if l.strip()]
    union_dir = Path(out_dir) / 'union'
    union_dir.mkdir(parents=True, exist_ok=True)
    npz_path = union_dir / f'{condition}_union_features.npz'
    meta_path = union_dir / f'{condition}_union.json'
    if npz_path.exists() and meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text())
        if meta.get('encoder_revision') == runner.revision_field and meta.get('items') == len(rows):
            print(f'union features already extracted for {condition}, skip', flush=True)
            return npz_path, meta
    features = []
    with record_run(cost_log, kind='infer_latency_union_extract', model_id=runner.model_id,
                    items=len(rows), batch_size=batch_size, precision='bf16', seed=0,
                    notes=f'condition={condition}; paper-convention reference extraction') as run:
        loop_start = time.perf_counter()
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            emb = runner.encode_batch([r['path'] for r in batch])
            features.append(emb.cpu().numpy())
        sync(torch)
        loop_seconds = time.perf_counter() - loop_start
        np.savez(npz_path, image_ids=np.array([r['image_id'] for r in rows]),
                 features=np.concatenate(features), model_id=runner.model_id,
                 revision=runner.revision_field)
        meta = {'condition': condition, 'model_id': runner.model_id,
                'encoder_revision': runner.revision_field, 'items': len(rows),
                'batch_size': batch_size, 'encode_loop_seconds': loop_seconds,
                'peak_vram_allocated_gb': torch.cuda.max_memory_allocated() / 1e9,
                'peak_vram_reserved_gb': torch.cuda.max_memory_reserved() / 1e9,
                'file_bytes': npz_path.stat().st_size}
        run.notes = json.dumps(meta)
    meta['total_seconds'] = run.record.wall_seconds
    meta['gpu_hours'] = run.record.gpu_hours
    meta_path.write_text(json.dumps(meta, indent=2) + '\n')
    print(f'union extracted {condition}: {len(rows)} images, {loop_seconds:.1f}s', flush=True)
    return npz_path, meta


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
    for path in sorted(Path(out_dir).glob('pool/*_pool.json')) + \
            sorted(Path(out_dir).glob('union/*_union.json')):
        try:
            meta = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
        prep.append({'kind': 'pool_build' if 'pool' in path.name else 'union_extract',
                     'condition': meta.get('condition'), 'items': meta.get('pool_size') or meta.get('items'),
                     'batch_size': meta.get('batch_size'), 'total_seconds': meta.get('total_seconds'),
                     'gpu_hours': meta.get('gpu_hours'),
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
    p.add_argument('--condition', required=True,
                   choices=('siglip2_frozen', 'eg2_frozen', 'eg2_partial_bce',
                            'eg2_partial_infonce', 'siglip2_partial'))
    p.add_argument('--task', default='task1,task1_dim,task2')
    p.add_argument('--cache-mode', default='nocache,cache')
    p.add_argument('--reps', type=int, default=None)
    p.add_argument('--warmup', type=int, default=None)
    p.add_argument('--limit', type=int, default=None, help='pilot: first N items per task')
    p.add_argument('--out-dir', type=Path, default=Path('results/infer_cost'))
    p.add_argument('--items-dir', type=Path, default=None)
    p.add_argument('--model-path', default=None, help='override encoder source (snapshot dir or HF id)')
    p.add_argument('--head-path', type=Path, default=None)
    p.add_argument('--cost-log', type=Path, default=None)
    p.add_argument('--build-pool', action='store_true')
    p.add_argument('--extract-union', action='store_true')
    p.add_argument('--force', action='store_true', help='rebuild pool/union even if present')
    p.add_argument('--images-manifest', type=Path, default=Path('manifests/images_all.jsonl'))
    return p


def main():
    args = make_parser().parse_args()
    config = infercost.load_simple_yaml(args.config)
    spec = config['conditions'][args.condition]
    if spec.get('kind') != 'encoder':
        raise ValueError(f'{args.condition} is not an encoder condition')
    tasks = parse_csv_list(args.task, TASKS, 'task')
    cache_modes = parse_csv_list(args.cache_mode, ('nocache', 'cache'), 'cache-mode')
    reps = args.reps if args.reps is not None else int(config['reps'])
    warmup = args.warmup if args.warmup is not None else int(config['warmup'])
    if reps < 1 or warmup < 0 or (args.limit is not None and args.limit < 1):
        raise ValueError('reps >= 1, warmup >= 0, limit >= 1 required')
    items_dir = args.items_dir or Path(config['items_dir'])
    items_by_task = {t: load_items(items_dir / f'{t}_items.json', TASK_ID[t]) for t in TASKS}
    paths = pool_paths(items_by_task)
    expected_pool = int(config.get('pool_expected_size') or len(paths))
    if len(paths) != expected_pool:
        raise ValueError(f'pool union is {len(paths)}, expected {expected_pool}')
    source = args.model_path or spec.get('encoder_path') or spec['model_id']
    head_path = args.head_path or Path(spec['head_path'])
    cost_log = args.cost_log or (args.out_dir / 'costs.jsonl')
    args.out_dir.mkdir(parents=True, exist_ok=True)

    runner = EncoderRunner(spec, source, head_path, cost_log, int(config['seed']))

    if args.build_pool:
        build_pool(runner, args.condition, paths, args.out_dir, cost_log,
                   int(config['pool_batch_size']), force=args.force)
    if args.extract_union:
        if not spec.get('frozen'):
            raise ValueError('--extract-union is defined for frozen conditions only')
        extract_union(runner, args.condition, args.images_manifest, args.out_dir,
                      cost_log, int(config['union_batch_size']), force=args.force)
    if args.build_pool or args.extract_union:
        write_aggregate(args.out_dir)
        return

    pool_cpu = pool_index = pool_sha = None
    pool_size = None
    if 'cache' in cache_modes:
        npz_path = args.out_dir / 'pool' / f'{args.condition}_pool.npz'
        if not npz_path.exists():
            raise RuntimeError(f'pool not found: {npz_path}; run --build-pool first')
        pool_cpu, pool_index, _ = load_pool(npz_path, paths, runner.revision_field,
                                            cost_log, runner.model_id)
        pool_sha = infercost.sha256_text('\n'.join(paths))
        pool_size = len(paths)

    idle_power, idle_method = infercost.measure_idle_power(
        seconds=float(config.get('idle_power_seconds') or 5.0),
        interval_seconds=float(config.get('power_interval_seconds') or 0.05))
    print(f'idle power: {idle_power} W (method={idle_method})', flush=True)

    import torch
    for rep in range(1, reps + 1):
        for cache_mode in cache_modes:
            pool_gpu = None
            if cache_mode == 'cache':
                pool_gpu = pool_cpu.cuda()
                sync(torch)
            for task in tasks:
                measure_block(runner, args.condition, spec, items_by_task[task], task,
                              cache_mode, rep, args.out_dir, cost_log, args.limit,
                              warmup, idle_power, idle_method, pool_gpu, pool_index,
                              pool_sha, pool_size)
            if pool_gpu is not None:
                del pool_gpu
                torch.cuda.empty_cache()
                sync(torch)
    summaries = write_aggregate(args.out_dir)
    print(f'aggregate: {len(summaries)} blocks in {args.out_dir}/infer_cost_summary.csv')


if __name__ == '__main__':
    main()
