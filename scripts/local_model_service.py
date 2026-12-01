"""Download a pinned model with checksums and manage two loopback vLLM replicas."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import requests

MODEL = 'cyankiwi/Qwen3.8-27B-AWQ-INT4'
REVISION = 'e3a700906e6a73ba4290b1873dc2ba8198527ab5'
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path.home() / '.cache/deepresearch/models' / MODEL.replace('/', '--') / REVISION
ENV_DIR = Path.home() / '.local/share/deepresearch-serving/qwen38-venv'
STATE = ROOT / 'outputs/ima_qwen38_20261110/deployment'


def download() -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    listing = STATE / 'model_files.json'
    if not listing.exists():
        response = requests.get(f'https://hf-mirror.com/api/models/{MODEL}/tree/{REVISION}', timeout=30)
        response.raise_for_status()
        listing.write_text(json.dumps(response.json(), indent=2))
    files = [x for x in json.loads(listing.read_text()) if x.get('type') == 'file']
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    chunk_size = 32 * 1024 * 1024

    def fetch_part(item: dict, start: int, end: int) -> Path:
        target = MODEL_DIR / (item['path'] + f'.part-{start:012d}')
        if target.exists() and target.stat().st_size == end - start + 1:
            return target
        url = f'https://hf-mirror.com/{MODEL}/resolve/{REVISION}/{item["path"]}'
        for attempt in range(4):
            try:
                with requests.get(url, headers={'Range': f'bytes={start}-{end}'}, stream=True, timeout=(15, 90)) as r:
                    r.raise_for_status()
                    if r.status_code != 206 or not r.headers.get('Content-Range', '').startswith(f'bytes {start}-{end}/'):
                        raise RuntimeError(f'Invalid range response: {item["path"]} {start}')
                    temp = target.with_suffix(target.suffix + '.tmp')
                    with temp.open('wb') as out:
                        for data in r.iter_content(1024 * 1024):
                            out.write(data)
                if temp.stat().st_size != end - start + 1:
                    raise RuntimeError('Incomplete part')
                temp.replace(target)
                return target
            except (requests.RequestException, RuntimeError):
                if attempt == 3:
                    raise
                time.sleep(min(2 ** attempt, 8))
        raise AssertionError('unreachable')

    completed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for item in files:
            path = MODEL_DIR / item['path']
            expected = item.get('lfs', {}).get('oid') or item.get('oid')
            is_lfs = bool(item.get('lfs'))
            def valid() -> bool:
                if not path.exists() or path.stat().st_size != item['size']:
                    return False
                digest = hashlib.sha256() if is_lfs else hashlib.sha1()
                if not is_lfs:
                    digest.update(f'blob {item["size"]}\0'.encode())
                with path.open('rb') as inp:
                    for data in iter(lambda: inp.read(8 * 1024 * 1024), b''):
                        digest.update(data)
                return digest.hexdigest() == expected
            if not valid():
                if is_lfs:
                    spans = [(start, min(start + chunk_size, item['size']) - 1)
                             for start in range(0, item['size'], chunk_size)]
                    futures = {pool.submit(fetch_part, item, a, b): a for a, b in spans}
                    parts = {}
                    for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
                        parts[futures[future]] = future.result()
                        if i % 8 == 0 or i == len(spans):
                            print(f'{item["path"]}: {i}/{len(spans)} parts', flush=True)
                    temp = path.with_suffix(path.suffix + '.assembling')
                    with temp.open('wb') as out:
                        for start in sorted(parts):
                            with parts[start].open('rb') as inp:
                                for data in iter(lambda: inp.read(8 * 1024 * 1024), b''):
                                    out.write(data)
                    temp.replace(path)
                else:
                    r = requests.get(f'https://hf-mirror.com/{MODEL}/resolve/{REVISION}/{item["path"]}', timeout=60)
                    r.raise_for_status()
                    path.write_bytes(r.content)
                if not valid():
                    raise RuntimeError(f'Checksum mismatch: {path}')
                for part in MODEL_DIR.glob(item['path'] + '.part-*'):
                    part.unlink()
            completed.append({'file': item['path'], 'bytes': item['size'], 'digest': expected})
            print(f'Verified {item["path"]}', flush=True)
    (STATE / 'verified_model.json').write_text(json.dumps({'model': MODEL, 'revision': REVISION, 'files': completed}, indent=2))


def start(max_seqs: int) -> None:
    if not (STATE / 'verified_model.json').exists():
        raise RuntimeError('Run download and checksum verification first')
    STATE.mkdir(parents=True, exist_ok=True)
    for gpu, port in [(0, 8100), (1, 8101)]:
        pidfile = STATE / f'gpu{gpu}.json'
        if pidfile.exists():
            old = json.loads(pidfile.read_text())
            try:
                os.kill(old['pid'], 0)
                print(f'GPU {gpu} process already running: {old["pid"]}')
                continue
            except ProcessLookupError:
                pass
        cmd = [str(ENV_DIR / 'bin/vllm'), 'serve', str(MODEL_DIR), '--served-model-name', MODEL,
               '--host', '127.0.0.1', '--port', str(port), '--tensor-parallel-size', '1',
               '--max-model-len', '32768', '--gpu-memory-utilization', '0.85',
               '--max-num-seqs', str(max_seqs), '--language-model-only',
               '--enable-auto-tool-choice', '--tool-call-parser', 'qwen3_coder',
               '--reasoning-parser', 'qwen3', '--disable-log-requests']
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
        with (STATE / f'gpu{gpu}.log').open('a') as log:
            process = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        pidfile.write_text(json.dumps({'pid': process.pid, 'gpu': gpu, 'port': port, 'command': cmd}, indent=2))
        print(f'Started GPU {gpu}: pid={process.pid} port={port}')


def status() -> None:
    for gpu, port in [(0, 8100), (1, 8101)]:
        try:
            r = requests.get(f'http://127.0.0.1:{port}/v1/models', timeout=3)
            print(gpu, r.status_code, r.json())
        except requests.RequestException as e:
            print(gpu, type(e).__name__)


def stop() -> None:
    for gpu in [0, 1]:
        file = STATE / f'gpu{gpu}.json'
        if not file.exists():
            continue
        info = json.loads(file.read_text())
        try:
            command = Path(f'/proc/{info["pid"]}/cmdline').read_bytes()
            if str(MODEL_DIR).encode() not in command:
                raise RuntimeError('PID no longer belongs to this model service')
            os.killpg(info['pid'], signal.SIGTERM)
            print('Stopped', info['pid'])
        except FileNotFoundError:
            pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['download', 'start', 'status', 'stop'])
    parser.add_argument('--max-num-seqs', type=int, choices=[1, 2, 4], default=4)
    args = parser.parse_args()
    if args.action == 'start':
        start(args.max_num_seqs)
    else:
        globals()[args.action]()
