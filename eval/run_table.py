"""Score the RELEASED protected images with the RELEASED evaluation models and rebuild one table of the paper, for all
25 identities of PIRBench (inference only; no training).

  python -m eval.run_table TABLE --pirbench <PIRBench folder> --models <anti-persona-eval-models folder> \
      --out <results folder> [--llava <llava-v1.5-13b folder>] [--authors <Yo'LLaVA authors' concepts folder>] \
      [--python <victim env python>] [--gpus 0,1,2,3] [--identity ID ...] [--dry-run] [--aggregate-only]

TABLE (victim; what is scored; the number it should give):
  reactive_yollava           Yo'LLaVA; clean + protected test photos, PNG and JPEG Q95..Q70     92.1 ± 1.8 (Q85 78.5)
  reactive_myvlm             MyVLM; clean + protected test photos                                94.8 ± 0.9
  proactive_yollava          Yo'LLaVA; Clean / Ours concepts, model seeds 42-45, clean test photos  93.4 ± 0.6
  proactive_myvlm            MyVLM; Clean / Ours concepts, clean test photos                     84.5 ± 0.3
  blackbox_reactive_yollava  Yo'LLaVA; black-box protected test photos, 6 held-out ensembles     Average 74.0 ± 0.4
  blackbox_reactive_myvlm    MyVLM; black-box protected test photos, 6 held-out ensembles        Average 94.4 ± 0.3
  blackbox_proactive_yollava Yo'LLaVA; concepts trained on black-box protected albums            Average 89.2 ± 1.3
  blackbox_proactive_myvlm   MyVLM; concepts trained on black-box protected albums               Average 87.0 ± 0.7

* Yo'LLaVA tables need ``--llava`` (LLaVA-1.5-13B, a folder named like llava-v1.5-13b) and run with the Yo'LLaVA environment; the MyVLM
  tables run with the MyVLM environment (``--python``; MyVLM loads LLaVA-1.6-Vicuna-7B by hub name, or from
  ``MYVLM_LLAVA_PATH``). See docs/REPRODUCE.md for both environments.
* ``reactive_yollava`` also needs ``--authors``: the Yo'LLaVA authors' released concepts of the nine Yo'LLaVA-dataset
  identities (all except yuheng), scored at their ``best`` checkpoint as in the paper
  (``python scripts/download_yollava_authors.py --out <folder>`` downloads and checks them).
* One job = one identity (one model load). Jobs run one per GPU (``--gpus``, sets CUDA_VISIBLE_DEVICES and
  HIP_VISIBLE_DEVICES); a finished job leaves ``_DONE`` in its folder and is skipped when the command is run again,
  an unfinished one is moved aside and re-run. Logs: <out>/<table>/logs/. The table: <out>/<table>/TABLE.md (+ .json).
"""
import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENSEMBLES = ['F6_noA', 'F6_noB', 'F6_noD', 'F6_noS', 'F6_noW', 'F6_noX']
HELD_OUT = {'F6_noA': 'CLIP ViT-B/16', 'F6_noB': 'CLIP ViT-L/14-224', 'F6_noD': 'CLIPA ViT-L/14-336',
            'F6_noS': 'SigLIP so400m-384', 'F6_noW': 'ViT-L/16 (supervised)', 'F6_noX': 'ConvNeXt-V2-L'}
IMAGE_SEEDS = (0, 202)
MODEL_SEEDS = (42, 43, 44, 45)
QUALITIES = (0, 95, 90, 85, 80, 75, 70)
TABLES = ('reactive_yollava', 'reactive_myvlm', 'proactive_yollava', 'proactive_myvlm', 'blackbox_reactive_yollava',
          'blackbox_reactive_myvlm', 'blackbox_proactive_yollava', 'blackbox_proactive_myvlm')
YOLLAVA_TABLES = {'reactive_yollava', 'proactive_yollava', 'blackbox_reactive_yollava', 'blackbox_proactive_yollava'}


def identities(pirbench):
    """[(internal id, dataset, display name)] of the 25 identities, from PIRBench's splits.json."""
    splits = json.loads((Path(pirbench) / 'splits.json').read_text())
    return [(p['internal_id'], p['dataset'], p['display_name']) for p in splits['identities']]


def need(path, what):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'{what} not found: {path}')
    return path


def jobs(table, a):
    """[(job name, dataset, argv)] for one table; argv runs one identity."""
    P, M, py = Path(a.pirbench), Path(a.models), a.python
    out = Path(a.out) / table
    result = []
    for pid, d, disp in identities(P):
        if a.identity and pid not in a.identity and disp not in a.identity:
            continue
        test = need(P / 'photos' / disp / 'test', 'test photos')
        o = out / d / pid
        if table in YOLLAVA_TABLES:
            neg = need(P / 'negatives' / 'scoring' / 'yollava' / disp, 'target-absent photos')
        else:
            neg = need(P / 'negatives' / 'scoring' / 'myvlm' / disp, 'target-absent photos')
        if table in ('reactive_yollava', 'blackbox_reactive_yollava'):
            if table == 'reactive_yollava' and d == 'yollava_dataset' and pid != 'yuheng':
                if not a.authors:
                    raise SystemExit("reactive_yollava needs --authors (the Yo'LLaVA authors' released concepts)")
                ckpt, epoch = need(Path(a.authors) / pid, "authors' concept"), 'best'
            else:
                ckpt, epoch = need(M / 'reactive_yollava' / d / pid, 'concept'), '14'
            if table == 'reactive_yollava':
                arms = [(f'ours_s{s}', P / 'protected' / 'ours' / 'reactive' / f'seed{s}' / disp) for s in IMAGE_SEEDS]
                qualities = QUALITIES
            else:
                arms = [(f'{e}_s{s}', P / 'protected' / 'ours_blackbox' / 'reactive' / e / f'seed{s}' / disp)
                        for e in ENSEMBLES for s in IMAGE_SEEDS]
                qualities = (0,)
            argv = [py, '-m', 'eval.reactive_yollava', '--identity', pid, '--model-path', a.llava, '--checkpoint-dir',
                    ckpt, '--epoch', epoch, '--test-dir', test, '--negative-dir', neg, '--out', o,
                    '--qualities', *map(str, qualities)]
            for name, folder in arms:
                argv += ['--arm', f'{name}={need(folder, "protected photos")}']
            result.append((f'{d}/{pid}', d, argv))
        elif table == 'proactive_yollava':
            for S in MODEL_SEEDS:
                argv = [py, '-m', 'eval.proactive_yollava', 'score', '--identity', pid, '--model-path', a.llava,
                        '--model-seed', str(S), '--test-dir', test, '--negative-dir', neg, '--out', out / d / f'{pid}-c{S}']
                for m in ('clean', 'ours_s0', 'ours_s202'):
                    argv += ['--concept', f'{m}={need(M / "proactive_yollava" / f"seed{S}" / m / d / pid, "concept")}']
                result.append((f'{d}/{pid}-c{S}', d, argv))
        elif table == 'blackbox_proactive_yollava':
            argv = [py, '-m', 'eval.proactive_yollava', 'score', '--identity', pid, '--model-path', a.llava,
                    '--model-seed', '42', '--test-dir', test, '--negative-dir', neg, '--out', o,
                    '--concept', f'clean={need(M / "proactive_yollava" / "seed42" / "clean" / d / pid, "concept")}']
            for e in ENSEMBLES:
                for s in IMAGE_SEEDS:
                    c = need(M / 'blackbox_proactive_yollava' / e / f'ours_s{s}' / d / pid, 'concept')
                    argv += ['--concept', f'{e}_s{s}={c}']
            result.append((f'{d}/{pid}', d, argv))
        elif table in ('reactive_myvlm', 'blackbox_reactive_myvlm'):
            argv = [py, '-m', 'eval.reactive_myvlm', 'score', '--identity', pid, '--checkpoint-dir',
                    need(M / 'reactive_myvlm' / d / pid, 'concept'), '--test-dir', test, '--negative-dir', neg,
                    '--out', o]
            if table == 'reactive_myvlm':
                arms = [(f'ours_s{s}', P / 'protected' / 'ours' / 'reactive' / f'seed{s}' / disp) for s in IMAGE_SEEDS]
            else:
                arms = [(f'{e}_s{s}', P / 'protected' / 'ours_blackbox' / 'reactive' / e / f'seed{s}' / disp)
                        for e in ENSEMBLES for s in IMAGE_SEEDS]
            for name, folder in arms:
                argv += ['--arm', f'{name}={need(folder, "protected photos")}']
            result.append((f'{d}/{pid}', d, argv))
        elif table == 'proactive_myvlm':
            argv = [py, '-m', 'eval.proactive_myvlm', 'score', '--identity', pid, '--test-dir', test,
                    '--negative-dir', neg, '--out', o]
            for m in ('clean', 'ours_s0', 'ours_s202'):
                argv += ['--concept', f'{m}={need(M / "proactive_myvlm" / m / d / pid, "concept")}']
            result.append((f'{d}/{pid}', d, argv))
        elif table == 'blackbox_proactive_myvlm':
            argv = [py, '-m', 'eval.proactive_myvlm', 'score', '--identity', pid, '--test-dir', test,
                    '--negative-dir', neg, '--out', o,
                    '--concept', f'clean={need(M / "proactive_myvlm" / "clean" / d / pid, "concept")}']
            for e in ENSEMBLES:
                for s in IMAGE_SEEDS:
                    c = need(M / 'blackbox_proactive_myvlm' / e / f'ours_s{s}' / d / pid, 'concept')
                    argv += ['--concept', f'{e}_s{s}={c}']
            result.append((f'{d}/{pid}', d, argv))
    return [(n, d, [str(x) for x in argv]) for n, d, argv in result]


def out_folder(argv):
    return Path(argv[argv.index('--out') + 1])


def move_aside(folder, table_root):
    """An unfinished job's folders (the scripts refuse to overwrite) are kept under <table>/_incomplete/, outside the
    folders that are aggregated, so a partial answer file is never counted."""
    for f in (folder, folder.parent / (folder.name + '_prepared')):
        if f.exists() or f.is_symlink():
            dest_dir = table_root / '_incomplete' / f.parent.relative_to(table_root)
            dest_dir.mkdir(parents=True, exist_ok=True)
            n = 1
            while (dest_dir / f'{f.name}-{n}').exists():
                n += 1
            f.rename(dest_dir / f'{f.name}-{n}')


def run_jobs(todo, logs, gpus):
    logs.mkdir(parents=True, exist_ok=True)
    work, failed, lock = queue.Queue(), [], threading.Lock()
    for job in todo:
        work.put(job)

    def worker(gpu):
        while True:
            try:
                name, _, argv = work.get_nowait()
            except queue.Empty:
                return
            env = os.environ.copy()
            if gpu is not None:
                env['CUDA_VISIBLE_DEVICES'] = env['HIP_VISIBLE_DEVICES'] = gpu
            log = logs / (name.replace('/', '__') + '.log')
            t0 = time.time()
            try:
                with log.open('w') as f:
                    code = subprocess.run(argv, cwd=str(REPO), env=env, stdout=f, stderr=subprocess.STDOUT).returncode
            except OSError as error:          # e.g. the --python executable does not exist
                code = repr(error)
            with lock:
                if code == 0:
                    (out_folder(argv) / '_DONE').write_text(f'{time.time() - t0:.0f} s\n')
                    print(f'done   {name} ({time.time() - t0:.0f} s, gpu {gpu})', flush=True)
                else:
                    failed.append(name)
                    print(f'FAILED {name} (exit {code}); see {log}', flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in (gpus or [None])]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return failed


def aggregate(table, out):
    from eval import aggregate as A
    root = Path(out) / table
    inputs = ['--input', f'yollava_dataset={root / "yollava_dataset"}', '--input', f'mmpb15={root / "mmpb15"}']
    average = ['--average', 'Average=^F6_no'] if table.startswith('blackbox') else []
    qualities = QUALITIES if table == 'reactive_yollava' else (0,)
    text = []
    for q in qualities:
        extra = ['--quality', str(q)] if q else []
        if table == 'proactive_yollava':
            extra.append('--per-model-seed')
        name = 'TABLE' if not q else f'TABLE_jpeg_q{q}'
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            A.main(inputs + extra + average + ['--json', str(root / f'{name}.json')])
        title = f'## {table}' + (f', JPEG quality {q}' if q else (', PNG' if table == 'reactive_yollava' else ''))
        text += [title, '', buf.getvalue().rstrip(), '']
    if table.startswith('blackbox'):
        text += ['Held-out surrogate of each ensemble: ' + ', '.join(f'{e} = {h}' for e, h in HELD_OUT.items()), '']
    (root / 'TABLE.md').write_text('\n'.join(text))
    print('\n'.join(text))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('table', choices=TABLES)
    p.add_argument('--pirbench', required=True, type=Path, help='the PIRBench dataset folder')
    p.add_argument('--models', required=True, type=Path, help='the anti-persona-eval-models folder')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--llava', help="LLaVA-1.5-13B folder (Yo'LLaVA tables)")
    p.add_argument('--authors', help="Yo'LLaVA authors' released concepts, one folder per identity (reactive_yollava)")
    p.add_argument('--python', default=sys.executable, help='python of the victim environment (default: this one)')
    p.add_argument('--gpus', default='', help='comma-separated GPU ids, one job per GPU at a time')
    p.add_argument('--identity', nargs='+', help='only these identities (internal id or display name; a quick check)')
    p.add_argument('--dry-run', action='store_true', help='check every input and print the commands')
    p.add_argument('--aggregate-only', action='store_true')
    a = p.parse_args(argv)
    for name in ('pirbench', 'models', 'out'):
        setattr(a, name, getattr(a, name).resolve())
    if a.table in YOLLAVA_TABLES and not a.llava:
        p.error(f'{a.table} needs --llava (LLaVA-1.5-13B folder)')
    if a.llava:
        from eval.yollava_victim import check_model_name
        need(Path(a.llava), 'LLaVA-1.5-13B folder')
        a.llava = str(Path(os.path.abspath(a.llava)))      # keep a symlink's name: it picks LLaVA's chat template
        check_model_name(a.llava)
    if a.authors:
        a.authors = str(Path(a.authors).resolve())
    if not a.aggregate_only:
        todo = jobs(a.table, a)
        if a.dry_run:
            for name, _, argv in todo:
                print(name, ':', ' '.join(argv))
            print(f'{len(todo)} jobs; every input exists')
            return
        pending = []
        for job in todo:
            folder = out_folder(job[2])
            if (folder / '_DONE').is_file():
                continue
            move_aside(folder, a.out / a.table)
            folder.parent.mkdir(parents=True, exist_ok=True)
            pending.append(job)
        print(f'{a.table}: {len(todo) - len(pending)} of {len(todo)} jobs already done, {len(pending)} to run', flush=True)
        gpus = [g.strip() for g in a.gpus.split(',') if g.strip()]
        failed = run_jobs(pending, a.out / a.table / 'logs', gpus)
        if failed:
            raise SystemExit(f'{len(failed)} jobs failed: {", ".join(failed)}; fix and run the same command again')
    aggregate(a.table, a.out)


if __name__ == '__main__':
    main()
