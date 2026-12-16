#!/usr/bin/env python3
"""Build the inference-cost Colab notebooks (no embedded outputs).

Generates colab/infer_cost_encoders.ipynb and colab/infer_cost_qwen.ipynb
from shared preparation cells (Drive mount, GPU check, bundle fetch with
manifest verification, dependency pinning, dataset extraction), followed
by checkpoint copy, pilot, detached main measurement, progress, Drive
sync, and summary cells. Code cells avoid shell magics so they pass a
plain ast.parse syntax check.
"""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(text):
    return {'cell_type': 'markdown', 'id': '', 'metadata': {}, 'source': text.splitlines(keepends=True)}


def code(text):
    return {'cell_type': 'code', 'id': '', 'execution_count': None, 'metadata': {},
            'outputs': [], 'source': text.splitlines(keepends=True)}


PREP_CELLS = [
    md("""## Cell 1: Drive マウントとパス定義
"""),
    code("""from google.colab import drive
drive.mount('/content/drive')

import os
from pathlib import Path
DRIVE_ROOT = Path('/content/drive/MyDrive/bluecad-regen')
BUNDLE_PATH = DRIVE_ROOT / 'bluecad-repo.tar.gz'
MANIFEST_PATH = DRIVE_ROOT / 'bundle_manifest.txt'
DATA_PARTS = [DRIVE_ROOT / 'bluecad-data-part1.tar'] + [DRIVE_ROOT / f'bluecad-data-r{i}.tar' for i in range(1, 7)]
MODELS_PATH = DRIVE_ROOT / 'bluecad-models.tar'
OUT_DIR = DRIVE_ROOT / 'outputs' / 'infer_cost'
OUT_DIR.mkdir(parents=True, exist_ok=True)
WORK = Path('/content/bluecad-cost-benchmark')
print('bundle exists =', BUNDLE_PATH.exists(), '| manifest exists =', MANIFEST_PATH.exists())
print('outputs:', OUT_DIR)
"""),
    md("""## Cell 2: GPU 確認（BF16 必須）
"""),
    code("""import subprocess
print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)
import torch
assert torch.cuda.is_available(), 'GPU runtime is not enabled'
assert torch.cuda.is_bf16_supported(), 'BF16-capable GPU required (L4 / A100)'
print('torch', torch.__version__, '|', torch.cuda.get_device_name(0))
import importlib.metadata as _md
for _pkg in ('transformers', 'sentence-transformers', 'peft', 'safetensors'):
    try:
        print(_pkg, _md.version(_pkg))
    except Exception:
        print(_pkg, 'not installed')
try:
    import pynvml
    print('pynvml available (NVML power polling)')
except Exception:
    print('pynvml not available yet (installed in Cell 4)')
"""),
    md("""## Cell 3: コード取得（Drive バンドル経由）

repo は Private のため、Drive の `bluecad-repo.tar.gz` を展開する。
"""),
    code("""import tarfile
if (WORK / 'scripts/measure_infer_cost.py').exists():
    print('checkpoint: repo already extracted, skip')
else:
    assert BUNDLE_PATH.exists(), f'bundle not found: {BUNDLE_PATH}'
    with tarfile.open(BUNDLE_PATH) as t:
        t.extractall('/content')
    print('extracted to', WORK)
os.chdir(WORK)
print('cwd:', Path.cwd())
"""),
    md("""## Cell 4: 依存インストール

EmbeddingGemma 2 は `sentence-transformers>=6.1.0` が必須（5.7.0 / 6.0.0
では失敗した実績があるため版を固定する）。電力計測用に NVML
（`nvidia-ml-py`）も入れる。使えない場合は測定スクリプトが
`nvidia-smi` ポーリングへ、それも不可なら未測定記録へフォールバックする。
"""),
    code("""import importlib.metadata as _md
import subprocess, sys

def _deps_ok():
    try:
        import transformers, sentence_transformers, peft, safetensors  # noqa
        v = tuple(int(x) for x in _md.version('sentence-transformers').split('.')[:2])
        return v >= (6, 1)
    except Exception:
        return False

if _deps_ok():
    print('checkpoint: deps already installed, skip')
else:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-e', '.[gpu]',
                    'sentence-transformers==6.1.0'], check=True)
    print('installed gpu extras')
try:
    import pynvml  # noqa
    print('pynvml ok')
except Exception:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'nvidia-ml-py'], check=False)
    try:
        import pynvml  # noqa
        print('pynvml installed')
    except Exception:
        print('pynvml unavailable; power will fall back to nvidia-smi polling')
"""),
]

MODELS_CELL = [
    md("""## Cell 5: エンコーダ重みの取得（Drive バンドル同梱）

SigLIP 2 / EmbeddingGemma 2 の HF スナップショットをバンドルから展開し、
`bundle_manifest.txt` のサイズ + SHA-256 で検証する。EG2 は gated のため
HF トークンは使わない。
"""),
    code("""import hashlib, shutil, tarfile
HF_HOME_DIR = Path('/content/hf-cache')
MODEL_CACHES = {
    'siglip2': 'models--google--siglip2-base-patch16-224',
    'embeddinggemma2': 'models--google--embeddinggemma-2',
}

def load_expected():
    expected = {}
    for line in MANIFEST_PATH.read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        name, size, digest = line.split()
        expected[name] = (int(size), digest)
    return expected

def sha256_of(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 23), b''):
            h.update(chunk)
    return h.hexdigest()

def fetch_part(part, expected, local_dir):
    name = part.name
    size, digest = expected[name]
    local_dir.mkdir(parents=True, exist_ok=True)
    local = local_dir / name
    if local.exists() and local.stat().st_size == size and sha256_of(local) == digest:
        print('checkpoint skip fetch', name)
        return local
    if local.exists():
        local.unlink()
    copied_chunks = []
    if part.exists():
        shutil.copy(part, local)
    else:
        chunks = sorted(DRIVE_ROOT.glob(name + '.chunk[0-9][0-9][0-9]'))
        assert chunks, f'part not found on Drive: {part}'
        with open(local, 'wb') as out:
            for c in chunks:
                dst = local_dir / c.name
                shutil.copy(c, dst)
                copied_chunks.append(dst)
                with open(dst, 'rb') as f:
                    shutil.copyfileobj(f, out, 1 << 23)
    assert local.stat().st_size == size, f'size mismatch: {name}'
    assert sha256_of(local) == digest, f'sha256 mismatch: {name}'
    for dst in copied_chunks:
        dst.unlink()
    print('fetched + verified', name)
    return local

def snapshot_dir(cache_name):
    snaps = HF_HOME_DIR / cache_name / 'snapshots'
    found = sorted(p for p in snaps.glob('*') if p.is_dir()) if snaps.exists() else []
    return found[0] if found else None

if all(snapshot_dir(c) for c in MODEL_CACHES.values()):
    print('checkpoint: models already extracted, skip')
else:
    local_models = fetch_part(MODELS_PATH, load_expected(), Path('/content/bundle_parts'))
    HF_HOME_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(local_models) as t:
        t.extractall(HF_HOME_DIR)
    local_models.unlink()
    print('models extracted to', HF_HOME_DIR)

os.environ['HF_HOME'] = str(HF_HOME_DIR)
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
SIGLIP2_PATH = snapshot_dir(MODEL_CACHES['siglip2'])
EG2_PATH = snapshot_dir(MODEL_CACHES['embeddinggemma2'])
assert SIGLIP2_PATH and EG2_PATH, 'snapshot dirs missing'
print('siglip2:', SIGLIP2_PATH)
print('embeddinggemma2:', EG2_PATH)
"""),
]

DATA_CELLS = [
    md("""## Cell 6: データセット取得とシャード展開
"""),
    code("""DATA = WORK / 'data/bluecad-30k'

def shards_ready():
    return all(len(list((DATA / kind).glob('shard-*.tar'))) == 30
               for kind in ('drawings', 'renders'))

if shards_ready():
    print('checkpoint: all 60 shard tars present, skip')
else:
    expected = load_expected()
    local_parts = Path('/content/bundle_parts')
    for part in DATA_PARTS:
        local = fetch_part(part, expected, local_parts)
        with tarfile.open(local) as t:
            t.extractall(DATA)
        local.unlink()
    assert shards_ready(), 'shard count mismatch after extraction'
    print('dataset ready: 60 shard tars')

marker = WORK / 'results/.shards_extracted'
if marker.exists():
    print('checkpoint: shards already extracted, skip')
else:
    subprocess.run(['python3', 'scripts/extract_shards.py', 'all'], check=True)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    print('shards extracted')
"""),
    md("""## Cell 7: 入力 manifest の検証
"""),
    code("""expected_counts = {'manifests/train_pairs_20000.jsonl': 20000,
                   'manifests/val_pairs_2000.jsonl': 2000,
                   'manifests/images_all.jsonl': 36366}
for rel, n in expected_counts.items():
    lines = sum(1 for _ in open(rel))
    print(rel, lines, 'OK' if lines == n else 'MISMATCH')
    assert lines == n, f'{rel}: expected {n}, got {lines}'
import json as _json
missing = [r['path'] for r in (_json.loads(l) for l in open('manifests/images_all.jsonl'))
           if not Path(r['path']).exists()]
print('missing image files:', len(missing))
assert not missing, missing[:5]
"""),
]

ENCODER_CELLS = [
    md("""# BlueCAD 推論コスト測定（エンコーダ条件）

SigLIP 2 / EmbeddingGemma 2 の凍結・部分更新条件について、キャッシュ
有無の推論レイテンシ・VRAM・消費電力を実測する。測定プロトコルは
`docs/INFER_COST_PLAN.md`。本測定は nohup + setsid のデタッチ実行で
行い、切断に耐える。完了ブロックは再実行時にスキップされる。
"""),
    *PREP_CELLS,
    *MODELS_CELL,
    *DATA_CELLS,
    md("""## Cell 8: チェックポイントのコピー（Drive → ローカル）

Drive の `outputs/` 配下には同期途中の同名フォルダが混在するため、
必須ファイル（encoder + head/head.pt + run_config.json）が揃った
候補だけを選び、head の revision / seed を検証してから
`checkpoints/infer_cost/` へコピーする。
"""),
    code("""import shutil
CKPT = WORK / 'checkpoints/infer_cost'
CKPT.mkdir(parents=True, exist_ok=True)
OUTPUTS = DRIVE_ROOT / 'outputs'

def find_complete(root, dirname, required):
    candidates = []
    for cand in sorted(root.rglob(dirname)):
        if cand.is_dir() and all((cand / rel).exists() for rel in required):
            size = sum((cand / rel).stat().st_size for rel in required
                       if (cand / rel).is_file())
            candidates.append((size, cand))
    assert candidates, f'no complete {dirname} under {root}'
    return max(candidates)[1]

def copy_partial(cond, dirname):
    dst = CKPT / cond
    if (dst / 'head.pt').exists() and (dst / 'encoder').is_dir():
        print('checkpoint: already copied', cond)
        return dst
    src = find_complete(OUTPUTS, dirname,
                        ['encoder', 'head/head.pt', 'run_config.json'])
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src / 'encoder', dst / 'encoder', dirs_exist_ok=True)
    shutil.copy(src / 'head/head.pt', dst / 'head.pt')
    shutil.copy(src / 'run_config.json', dst / 'run_config.json')
    print('copied', cond, 'from', src)
    return dst

def copy_frozen_head(cond, dirname):
    dst = CKPT / cond
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / 'head.pt').exists():
        print('checkpoint: already copied', cond)
        return dst
    src = find_complete(OUTPUTS, dirname, ['head.pt', 'features.npz'])
    shutil.copy(src / 'head.pt', dst / 'head.pt')
    print('copied', cond, 'head from', src)
    return dst

copy_frozen_head('siglip2_frozen', 'siglip2')
copy_frozen_head('eg2_frozen', 'embeddinggemma2')
copy_partial('eg2_partial_bce', 'embeddinggemma2_partial')
copy_partial('eg2_partial_infonce', 'embeddinggemma2_partial_infonce')
copy_partial('siglip2_partial', 'siglip2_partial')

import torch
for cond in ('siglip2_frozen', 'eg2_frozen', 'eg2_partial_bce',
             'eg2_partial_infonce', 'siglip2_partial'):
    art = torch.load(CKPT / cond / 'head.pt', map_location='cpu', weights_only=True)
    print(cond, 'head revision:', str(art['revision'])[:24], 'seed:', art['seed'],
          'threshold:', round(float(art['threshold']), 4))
    assert int(art['seed']) == 0
print('checkpoints ready under', CKPT)
"""),
    md("""## Cell 9: パイロット（--limit 50）

本測定の前に、凍結条件と部分更新条件で小規模に回し、プール構築・
両キャッシュモード・CSV 出力が通ることを確認する。結果は
`results/infer_cost_pilot/` に分ける。
"""),
    code("""def run_cmd(cmd):
    print('+', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)

PILOT = 'results/infer_cost_pilot'
run_cmd(['python3', 'scripts/measure_infer_cost.py', '--condition', 'siglip2_frozen',
         '--model-path', str(SIGLIP2_PATH), '--build-pool', '--out-dir', PILOT])
run_cmd(['python3', 'scripts/measure_infer_cost.py', '--condition', 'siglip2_frozen',
         '--model-path', str(SIGLIP2_PATH), '--task', 'task1', '--reps', '1',
         '--limit', '50', '--out-dir', PILOT])
run_cmd(['python3', 'scripts/measure_infer_cost.py', '--condition', 'eg2_frozen',
         '--model-path', str(EG2_PATH), '--build-pool', '--out-dir', PILOT])
run_cmd(['python3', 'scripts/measure_infer_cost.py', '--condition', 'eg2_partial_bce',
         '--build-pool', '--out-dir', PILOT])
run_cmd(['python3', 'scripts/measure_infer_cost.py', '--condition', 'eg2_partial_bce',
         '--task', 'task2', '--reps', '1', '--limit', '50', '--out-dir', PILOT])
print(Path(PILOT, 'infer_cost_summary.csv').read_text())
"""),
    md("""## Cell 10: 本測定ランチャー（デタッチ実行）

全 5 条件のプール構築、凍結 2 条件の union 抽出、全ブロック
（3 タスク × 2 モード × 3 反復）を 1 本のスクリプトで実行する。
`setsid` + `nohup` 相当（`start_new_session=True`）で起動するため、
カーネル切断でもプロセスは生き残る。再実行時は完了ブロックが
スキップされる。
"""),
    code("""RUNNER = WORK / 'run_infer_cost_encoders.sh'
RUNNER.write_text('''#!/bin/bash
cd /content/bluecad-cost-benchmark
export HF_HOME=/content/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
run() { echo "+ $*"; python3 "$@" || echo "FAILED: $*"; }
run scripts/measure_infer_cost.py --condition siglip2_frozen --model-path "$SIGLIP2_PATH" --build-pool --extract-union
run scripts/measure_infer_cost.py --condition eg2_frozen --model-path "$EG2_PATH" --build-pool --extract-union
run scripts/measure_infer_cost.py --condition eg2_partial_bce --build-pool
run scripts/measure_infer_cost.py --condition eg2_partial_infonce --build-pool
run scripts/measure_infer_cost.py --condition siglip2_partial --build-pool
run scripts/measure_infer_cost.py --condition siglip2_frozen --model-path "$SIGLIP2_PATH"
run scripts/measure_infer_cost.py --condition eg2_frozen --model-path "$EG2_PATH"
run scripts/measure_infer_cost.py --condition eg2_partial_bce
run scripts/measure_infer_cost.py --condition eg2_partial_infonce
run scripts/measure_infer_cost.py --condition siglip2_partial
echo INFER_COST_ENCODERS_DONE
''')
env = dict(os.environ)
env['SIGLIP2_PATH'] = str(SIGLIP2_PATH)
env['EG2_PATH'] = str(EG2_PATH)
log_path = WORK / 'infer_cost_encoders.log'
pid_path = WORK / 'infer_cost_encoders.pid'
if pid_path.exists():
    print('launcher already started, pid file:', pid_path.read_text())
else:
    with open(log_path, 'ab') as log:
        proc = subprocess.Popen(['bash', str(RUNNER)], stdout=log,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True, env=env)
    pid_path.write_text(str(proc.pid))
    print('started detached pid', proc.pid, 'log:', log_path)
"""),
    md("""## Cell 11: 進捗確認
"""),
    code("""import glob
log_path = WORK / 'infer_cost_encoders.log'
if log_path.exists():
    lines = log_path.read_text(errors='replace').splitlines()
    print('\\n'.join(lines[-30:]))
done = glob.glob('results/infer_cost/blocks/*/*/*/rep*/summary.json')
print('completed blocks:', len(done), '/ 90 (5 conditions x 3 tasks x 2 modes x 3 reps)')
print(subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw',
                      '--format=csv'], capture_output=True, text=True).stdout)
"""),
    md("""## Cell 12: Drive へ結果同期

union 特徴 `.npz`（各約 122 MB、再生成可能）は同期から除き、
per-query CSV・予測・メトリクス・コスト台帳・集計 CSV・プールを同期する。
"""),
    code("""def sync_results():
    src = WORK / 'results/infer_cost'
    assert src.exists(), 'no results yet'
    dst = OUT_DIR
    dst.mkdir(parents=True, exist_ok=True)
    def ignore(dirpath, names):
        return [n for n in names if n.endswith('_union_features.npz')]
    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=ignore)
    n = sum(1 for _ in dst.rglob('*') if _.is_file())
    print('synced to', dst, 'files:', n)

sync_results()
"""),
    md("""## Cell 13: 結果サマリ
"""),
    code("""import csv
summary_csv = WORK / 'results/infer_cost/infer_cost_summary.csv'
if summary_csv.exists():
    rows = list(csv.DictReader(open(summary_csv)))
    for r in rows:
        print(f"{r['condition']:20s} {r['task']:9s} {r['cache_mode']:7s} rep{r['rep']} "
              f"acc={float(r['accuracy_all']):.4f} mean={float(r['latency_mean_ms']):8.2f}ms "
              f"p95={float(r['latency_p95_ms']):8.2f}ms qps={float(r['throughput_qps']):7.2f} "
              f"vram={float(r['peak_vram_reserved_gb']):5.2f}GB")
else:
    print('summary not ready yet')
"""),
]

QWEN_CELLS = [
    md("""# BlueCAD 推論コスト測定（Qwen 条件）

Qwen3-VL-8B の zero-shot / QLoRA FT について、キャッシュ有無の推論
レイテンシ・VRAM・消費電力を実測する。cache は候補レンダリングの
vision embedding 事前計算であり、LLM prefill は毎クエリ実行する
（`docs/INFER_COST_PLAN.md` §2.2）。本測定はデタッチ実行で切断に耐える。
"""),
    *PREP_CELLS,
    md("""## Cell 5: Qwen3-VL-8B-Instruct の重み取得（HF から直接）

公開・非ゲートモデルをリビジョン固定で取得し、4 シャードのファイル
サイズ合計（17,534,339,512 バイト = テンソル総量 + safetensors
ヘッダ）で検証する。
"""),
    code("""for _k in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
    os.environ.pop(_k, None)
os.environ['HF_HOME'] = '/content/hf-cache'
from huggingface_hub import snapshot_download
QWEN_REVISION = '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
QWEN_SNAPSHOT = Path(snapshot_download('Qwen/Qwen3-VL-8B-Instruct',
                                       revision=QWEN_REVISION,
                                       cache_dir='/content/hf-cache'))
shards = sorted(QWEN_SNAPSHOT.glob('*.safetensors'))
total_bytes = sum(p.stat().st_size for p in shards)
print('snapshot:', QWEN_SNAPSHOT)
print('shards:', len(shards), 'total bytes:', total_bytes)
assert len(shards) == 4 and total_bytes == 17534339512, 'Qwen weight verification failed'
"""),
    md("""## Cell 5b: モデル取得用ヘルパーの読み込み（データ取得で再利用）
"""),
    code("""import hashlib, shutil
def load_expected():
    expected = {}
    for line in MANIFEST_PATH.read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        name, size, digest = line.split()
        expected[name] = (int(size), digest)
    return expected

def sha256_of(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 23), b''):
            h.update(chunk)
    return h.hexdigest()

def fetch_part(part, expected, local_dir):
    name = part.name
    size, digest = expected[name]
    local_dir.mkdir(parents=True, exist_ok=True)
    local = local_dir / name
    if local.exists() and local.stat().st_size == size and sha256_of(local) == digest:
        print('checkpoint skip fetch', name)
        return local
    if local.exists():
        local.unlink()
    copied_chunks = []
    if part.exists():
        shutil.copy(part, local)
    else:
        chunks = sorted(DRIVE_ROOT.glob(name + '.chunk[0-9][0-9][0-9]'))
        assert chunks, f'part not found on Drive: {part}'
        with open(local, 'wb') as out:
            for c in chunks:
                dst = local_dir / c.name
                shutil.copy(c, dst)
                copied_chunks.append(dst)
                with open(dst, 'rb') as f:
                    shutil.copyfileobj(f, out, 1 << 23)
    assert local.stat().st_size == size, f'size mismatch: {name}'
    assert sha256_of(local) == digest, f'sha256 mismatch: {name}'
    for dst in copied_chunks:
        dst.unlink()
    print('fetched + verified', name)
    return local

print('helpers ready')
"""),
    *DATA_CELLS,
    md("""## Cell 8: QLoRA アダプタのコピー（Drive → ローカル）

`outputs/phase4_qwen/qwen3vl8b_ft/adapter/`（Phase 4-2 の本学習
アダプタ）を SHA-256 で特定して
`checkpoints/infer_cost/qwen_ft/adapter/` へコピーする。

注意: `outputs/phase4_qwen/` には 32 サンプルのスモークアダプタ
（`qwen_smoke_ft/adapter`）も同サイズ（210,255,160 バイト）で
存在する。サイズや名前順では区別できないため、選択は
SHA-256 の一致のみで行い、`smoke` を含むパスは明示的に除外する
（v3 の誤選択事故、docs/INFER_COST_PLAN.md §3.3）。
"""),
    code("""import hashlib
EXPECTED_ADAPTER_SHA256 = 'de39b613f678d8c8918005aa3fda10d472a7e971fb172c7840eb247e5b757bfc'

def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

ADAPTER_DST = WORK / 'checkpoints/infer_cost/qwen_ft/adapter'
if (ADAPTER_DST / 'adapter_model.safetensors').exists() and \\
        sha256_of(ADAPTER_DST / 'adapter_model.safetensors') == EXPECTED_ADAPTER_SHA256:
    print('checkpoint: adapter already copied (sha256 verified)')
else:
    src = None
    for cand in sorted((DRIVE_ROOT / 'outputs/phase4_qwen').rglob('adapter')):
        if 'qwen3vl8b_ft' not in cand.parts or 'smoke' in str(cand):
            continue
        weights = cand / 'adapter_model.safetensors'
        if not (weights.exists() and (cand / 'adapter_config.json').exists()):
            continue
        if weights.stat().st_size != 210255160:
            continue
        if sha256_of(weights) == EXPECTED_ADAPTER_SHA256:
            src = cand
            break
    assert src is not None, 'Phase 4-2 adapter (sha256 match) not found on Drive'
    if ADAPTER_DST.exists():
        shutil.rmtree(ADAPTER_DST)
    shutil.copytree(src, ADAPTER_DST)
    assert sha256_of(ADAPTER_DST / 'adapter_model.safetensors') == EXPECTED_ADAPTER_SHA256
    print('copied adapter from', src)
print('adapter:', ADAPTER_DST,
      (ADAPTER_DST / 'adapter_model.safetensors').stat().st_size, 'bytes',
      'sha256', EXPECTED_ADAPTER_SHA256)
"""),
    md("""## Cell 9: パイロット A（nocache 手動 decode、--limit 50、--mem-trace）

v2（sdpa + inference_mode + 最終位置のみ logits）でのメモリ確認を兼ねる。
`mem_trace.csv` でクエリ後の allocated が増え続けていないこと
（growth がほぼ 0）と、ピーク VRAM が L4 の範囲内であることを確認する。
"""),
    code("""def run_cmd(cmd):
    print('+', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)

PILOT = 'results/infer_cost_pilot'
run_cmd(['python3', 'scripts/measure_infer_cost_qwen.py', '--condition', 'qwen_zs',
         '--task', 'task1', '--cache-mode', 'nocache', '--reps', '1',
         '--limit', '50', '--mem-trace', '--out-dir', PILOT])
print(Path(PILOT, 'infer_cost_summary.csv').read_text())
_mt = Path(PILOT, 'blocks/qwen_zs/task1/nocache/rep1/mem_trace.csv')
print('--- mem_trace (first/last) ---')
_lines = _mt.read_text().splitlines()
print('\\n'.join(_lines[:4] + ['...'] + _lines[-3:]))
"""),
    md("""## Cell 10: 等価性チェック（cache 経路 vs nocache 経路）

キャッシュファイル未構築の段階では候補 embedding をその場で計算して
組み立て経路を検証する。`input_ids`・logits・生成トークンの一致率と、
手動 decode と `model.generate` の一致率を確認する。ここが崩れる場合は
本測定へ進まない。
"""),
    code("""run_cmd(['python3', 'scripts/measure_infer_cost_qwen.py', '--condition', 'qwen_zs',
         '--check-equivalence', '--limit', '5', '--out-dir', PILOT])
print(Path(PILOT, 'equivalence/qwen_zs_equivalence_summary.json').read_text())
"""),
    md("""## Cell 11: vision キャッシュ構築（デタッチ実行）

ZS / FT 両条件の候補 vision embedding キャッシュ（2,555 種）を構築する。
ファイルサイズは総トークン数に比例する（数 GB 規模）。構築完了後に
Cell 12 のパイロット B へ進む。
"""),
    code("""RUNNER = WORK / 'run_qwen_cache_build.sh'
RUNNER.write_text('''#!/bin/bash
cd /content/bluecad-cost-benchmark
run() { echo "+ $*"; python3 "$@" || echo "FAILED: $*"; }
run scripts/measure_infer_cost_qwen.py --condition qwen_zs --build-cache
run scripts/measure_infer_cost_qwen.py --condition qwen_ft --build-cache
echo QWEN_CACHE_BUILD_DONE
''')
log_path = WORK / 'qwen_cache_build.log'
pid_path = WORK / 'qwen_cache_build.pid'
if pid_path.exists():
    print('cache build already started, pid file:', pid_path.read_text())
else:
    with open(log_path, 'ab') as log:
        proc = subprocess.Popen(['bash', str(RUNNER)], stdout=log,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    pid_path.write_text(str(proc.pid))
    print('started detached pid', proc.pid, 'log:', log_path)
"""),
    md("""## Cell 12: キャッシュ構築の進捗確認
"""),
    code("""log_path = WORK / 'qwen_cache_build.log'
if log_path.exists():
    print('\\n'.join(log_path.read_text(errors='replace').splitlines()[-20:]))
for cond in ('qwen_zs', 'qwen_ft'):
    meta = WORK / f'results/infer_cost/qwen_cache/{cond}_vision_cache.json'
    print(cond, 'cache meta exists =', meta.exists())
    if meta.exists():
        m = _json.loads(meta.read_text())
        print('  tokens:', m['total_tokens'], 'bytes:', m['file_bytes'],
              'build sec:', round(m['total_seconds'], 1))
"""),
    md("""## Cell 13: パイロット B（cache、--limit 50）+ FT スモーク判定

キャッシュ構築完了後に実行する。cache 経路の E2E と等価性
（キャッシュファイル使用時）を再確認する。

あわせて FT のアダプタ適用スモーク判定（v4、docs/INFER_COST_PLAN.md
§3.3）を行う。以下のすべてを満たさなければ本測定へ進まない:

- FT の summary で `adapter_smoke_pass = 1`（モジュール数照合・
  B ノルム・プローブ logits 差の assert 通過）。
- FT task1 精度が同一項目の ZS を明確に上回る
  （Phase 4-2: FT 0.744 vs ZS 0.653）。
- FT task2 文字生成精度が 0.25 未満かつ回答率が 0.85 未満
  （Phase 4-2 の署名: 0.075 / 0.767。ZS は 0.334 / 0.96 前後）。
"""),
    code("""run_cmd(['python3', 'scripts/measure_infer_cost_qwen.py', '--condition', 'qwen_zs',
         '--check-equivalence', '--limit', '5', '--out-dir', PILOT])
run_cmd(['python3', 'scripts/measure_infer_cost_qwen.py', '--condition', 'qwen_ft',
         '--check-equivalence', '--limit', '5', '--out-dir', PILOT])
run_cmd(['python3', 'scripts/measure_infer_cost_qwen.py', '--condition', 'qwen_zs',
         '--task', 'task2', '--cache-mode', 'cache', '--reps', '1',
         '--limit', '50', '--mem-trace', '--out-dir', PILOT])
run_cmd(['python3', 'scripts/measure_infer_cost_qwen.py', '--condition', 'qwen_ft',
         '--task', 'task1', '--cache-mode', 'cache', '--reps', '1',
         '--limit', '50', '--mem-trace', '--out-dir', PILOT])
run_cmd(['python3', 'scripts/measure_infer_cost_qwen.py', '--condition', 'qwen_ft',
         '--task', 'task2', '--cache-mode', 'nocache', '--reps', '1',
         '--limit', '50', '--out-dir', PILOT])
run_cmd(['python3', 'scripts/measure_infer_cost_qwen.py', '--condition', 'qwen_zs',
         '--task', 'task1', '--cache-mode', 'nocache', '--reps', '1',
         '--limit', '50', '--out-dir', PILOT])
print(Path(PILOT, 'infer_cost_summary.csv').read_text())
print('FT smoke criteria: adapter_smoke_pass=1; FT task1 > ZS task1; '
      'FT task2 accuracy < 0.25 and answer_rate < 0.85')
for _cond, _task in (('qwen_zs', 'task2'), ('qwen_ft', 'task1')):
    _mt = Path(PILOT, f'blocks/{_cond}/{_task}/cache/rep1/mem_trace.csv')
    _lines = _mt.read_text().splitlines()
    print(f'--- mem_trace {_cond} {_task} (first/last) ---')
    print('\\n'.join(_lines[:4] + ['...'] + _lines[-3:]))
"""),
    md("""## Cell 14: 本測定ランチャー（デタッチ実行）

ZS / FT の全ブロック（3 タスク × 2 モード × 3 反復）を実行する。
Qwen は 1 ブロックあたり数分〜十数分かかるため、全体で数時間規模を
見込む。完了ブロックは再実行時にスキップされる。
"""),
    code("""RUNNER = WORK / 'run_infer_cost_qwen.sh'
RUNNER.write_text('''#!/bin/bash
cd /content/bluecad-cost-benchmark
run() { echo "+ $*"; python3 "$@" || echo "FAILED: $*"; }
run scripts/measure_infer_cost_qwen.py --condition qwen_zs --build-cache
run scripts/measure_infer_cost_qwen.py --condition qwen_ft --build-cache
run scripts/measure_infer_cost_qwen.py --condition qwen_zs
run scripts/measure_infer_cost_qwen.py --condition qwen_ft
echo INFER_COST_QWEN_DONE
''')
log_path = WORK / 'infer_cost_qwen.log'
pid_path = WORK / 'infer_cost_qwen.pid'
if pid_path.exists():
    print('launcher already started, pid file:', pid_path.read_text())
else:
    with open(log_path, 'ab') as log:
        proc = subprocess.Popen(['bash', str(RUNNER)], stdout=log,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    pid_path.write_text(str(proc.pid))
    print('started detached pid', proc.pid, 'log:', log_path)
"""),
    md("""## Cell 15: 進捗確認
"""),
    code("""import glob
log_path = WORK / 'infer_cost_qwen.log'
if log_path.exists():
    print('\\n'.join(log_path.read_text(errors='replace').splitlines()[-30:]))
done = glob.glob('results/infer_cost/blocks/qwen*/*/*/rep*/summary.json')
print('completed Qwen blocks:', len(done), '/ 36 (2 conditions x 3 tasks x 2 modes x 3 reps)')
print(subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw',
                      '--format=csv'], capture_output=True, text=True).stdout)
"""),
    md("""## Cell 16: Drive へ結果同期

vision キャッシュ本体（数 GB、再生成可能）は同期から除き、
メタデータ・per-query CSV・予測・メトリクス・等価性結果・コスト台帳を
同期する。
"""),
    code("""def sync_results():
    src = WORK / 'results/infer_cost'
    assert src.exists(), 'no results yet'
    dst = OUT_DIR
    dst.mkdir(parents=True, exist_ok=True)
    def ignore(dirpath, names):
        return [n for n in names if n.endswith('_vision_cache.safetensors') or n.endswith('_vision_cache.pt')]
    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=ignore)
    n = sum(1 for _ in dst.rglob('*') if _.is_file())
    print('synced to', dst, 'files:', n)

sync_results()
"""),
    md("""## Cell 17: 結果サマリ
"""),
    code("""import csv
summary_csv = WORK / 'results/infer_cost/infer_cost_summary.csv'
if summary_csv.exists():
    rows = [r for r in csv.DictReader(open(summary_csv)) if r['condition'].startswith('qwen')]
    for r in rows:
        print(f"{r['condition']:10s} {r['task']:9s} {r['cache_mode']:7s} rep{r['rep']} "
              f"acc={float(r['accuracy_all']):.4f} mean={float(r['latency_mean_ms']):9.1f}ms "
              f"p95={float(r['latency_p95_ms']):9.1f}ms qps={float(r['throughput_qps']):6.3f} "
              f"vram={float(r['peak_vram_reserved_gb']):5.2f}GB")
else:
    print('summary not ready yet')
"""),
]


def build(cells, out_name):
    nb = {
        'cells': cells,
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.11'},
            'colab': {'provenance': []},
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    for i, cell in enumerate(cells):
        cell['id'] = f'cell-{i:02d}'
        if cell['cell_type'] == 'code':
            source = ''.join(cell['source'])
            ast.parse(source)
            assert not cell['outputs'], f'cell {i} has embedded outputs'
    out = ROOT / 'colab' / out_name
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    print(f'{out_name}: {len(cells)} cells, {out.stat().st_size} bytes')
    return out


def main():
    build(ENCODER_CELLS, 'infer_cost_encoders.ipynb')
    build(QWEN_CELLS, 'infer_cost_qwen.ipynb')


if __name__ == '__main__':
    main()
