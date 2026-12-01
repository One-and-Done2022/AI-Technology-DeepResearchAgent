"""Maintain recovery progress exports and bounded restarts of exited workers."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.recover_ima_jobs import status
from scripts.summarize_ima_recovery import export


def alive(pid):
    try:
        os.kill(pid, 0)
        if Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] == 'Z':
            return False
        return True
    except (ProcessLookupError, FileNotFoundError):
        return False


def start(root, name, args):
    with (root / f'{name}.log').open('a') as log:
        process = subprocess.Popen([sys.executable, '-u', *args, '--output', str(root)],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)
    return process.pid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--generation-pid', type=int, required=True)
    parser.add_argument('--evaluation-pid', type=int, required=True)
    parser.add_argument('--repair-pid', type=int, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    lock = (root / 'watch.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    generation, evaluation, repair = args.generation_pid, args.evaluation_pid, args.repair_pid
    restarts = {'generation': 0, 'evaluation': 0}
    while True:
        export(root)
        summary = json.loads((root / 'results/summary.json').read_text())
        if summary['requested_work_complete']:
            status(root, 'watch', state='complete', restarts=restarts)
            return
        blocked = []
        if summary['generation_counts']['tech'] < 120 and not alive(generation):
            if restarts['generation'] < 2:
                restarts['generation'] += 1
                generation = start(root, 'generate', ['scripts/recover_ima_jobs.py', 'generate'])
            else:
                blocked.append('Generation exited incomplete after bounded recovery attempts')
        if summary['full_evaluation_counts']['compression'] < 20 and not alive(evaluation) and not alive(repair):
            last_path = root / 'compression_evaluation_status.json'
            last = json.loads(last_path.read_text()) if last_path.exists() else {}
            if last.get('provider_blocked'):
                blocked.append(last['provider_blocked'])
            elif restarts['evaluation'] < 2:
                restarts['evaluation'] += 1
                repair = start(root, 'repair', ['scripts/repair_compression_evidence.py'])
            else:
                blocked.append('Compression scoring still missing after bounded repair attempts')
        status(root, 'watch', state='needs_attention' if blocked else 'running',
               generation_pid=generation, evaluation_pid=evaluation, repair_pid=repair,
               counts=summary['generation_counts'], fully_evaluated=summary['full_evaluation_counts'],
               restarts=restarts, errors=blocked)
        if blocked and not alive(generation) and not alive(evaluation) and not alive(repair):
            return
        time.sleep(50)


if __name__ == '__main__':
    main()
