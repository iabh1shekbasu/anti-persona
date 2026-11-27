"""The MyVLM victim as used for every MyVLM number in the paper (shared by reactive_myvlm.py and proactive_myvlm.py).

* MyVLM with the LLaVA backbone, VQA personalisation, PERSON concept, face concept head = insightface buffalo_l
  (``victims/myvlm/concept_heads/face_recognition/head_buffalo.py``, the upstream MyVLM head), gate threshold 0.675
  (cosine distance of a face to the concept keys), concept identifier ``sks`` (a neutral name; the person's real name
  never reaches the model: every occurrence in the captions and Q&A is replaced by ``sks``).
* Training (one concept per album, victim seed 42): MyVLM's ``concept_embedding_training/train.py`` run through
  ``victims/myvlm/train_vqa_fixed.py`` (one bug fix in the data loader: the caption instruction is appended to a COPY
  of a photo's Q&A list, so the 9 VQA : 1 caption mix stays fixed) and the refusal rule (when MyVLM refuses a person
  because of one unresolvable photo, that photo is replaced by the next usable photo of the album; see the wrapper's
  docstring). Config: 200 optimisation steps, lr 1.0, reg_lambda 10, batch 2 (min with the number of kept photos),
  save / val interval 25. A training photo in which buffalo_l finds no face is dropped (MyVLM's own face rule); an
  album with no usable photo is UNTRAINABLE.
* Backbone: LLaVA-1.6-Vicuna-7B in fp16 (``victims/myvlm/vlms/llava_wrapper.py``; upstream MyVLM loads it in 4-bit).
  The hub name ``liuhaotian/llava-v1.6-vicuna-7b`` is used unless ``MYVLM_LLAVA_PATH`` points to a local copy.
* Inference: MyVLM's ``inference/run_myvlm_inference.py`` at iteration 199 with the prompt
  ``"Can you see if sks is in this photo? Answer with a single word or phrase."``; decision = MyVLM's probe parser
  (eval/semantic_parser.myvlm_recognised). The gate row of every photo (did buffalo_l fire on it) is recorded.
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MYVLM_DIR = REPO / 'victims' / 'myvlm'
NEUTRAL = 'sks'
SEED = 42
ITERATION = 199
THRESHOLD = 0.675
PROMPT = 'Can you see if {concept} is in this photo? Answer with a single word or phrase.'
RECIPE = dict(optimization_steps=200, learning_rate=1.0, batch_size=2, reg_lambda=10.0, save_interval=25,
              val_interval=25)


def neutralize(text, identity):
    """Every whole-word, case-insensitive occurrence of the identity's name -> 'sks'."""
    return re.sub(r'(?i)\b' + re.escape(identity) + r'\b', NEUTRAL, text)


def _setup():
    """MyVLM's import path and the onnxruntime thread cap, in this process (victims/myvlm/_runtime.py)."""
    if str(MYVLM_DIR) not in sys.path:
        sys.path.insert(0, str(MYVLM_DIR))
    import _runtime
    _runtime.setup()


def _env():
    """Environment of the MyVLM subprocesses: MyVLM's folder on PYTHONPATH (the wrappers also set it themselves)."""
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([str(MYVLM_DIR)] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
    return env


def _head():
    _setup()
    from concept_heads.face_recognition.head_buffalo import FaceConceptHead
    return FaceConceptHead()


def concept_folder(checkpoint_dir, link_root):
    """MyVLM's inference config wants the concept in a folder named ``seed_<seed>``. A released concept folder
    (``<identity>/concept_embeddings_llava_vqa.pt``) is exposed through ``<link_root>/seed_42`` (a symlink)."""
    checkpoint_dir = Path(checkpoint_dir).resolve()
    if not (checkpoint_dir / 'concept_embeddings_llava_vqa.pt').is_file():
        raise FileNotFoundError(f'{checkpoint_dir}: no concept_embeddings_llava_vqa.pt')
    if checkpoint_dir.name.startswith('seed_'):
        return checkpoint_dir
    link = Path(link_root) / f'seed_{SEED}'
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if link.resolve() == checkpoint_dir:
            return link
        link.unlink()                       # stale or dangling link from an earlier call
    elif link.exists():
        raise FileExistsError(f'{link} exists and is not a link to {checkpoint_dir}')
    link.symlink_to(checkpoint_dir, target_is_directory=True)
    return link


def build_album(photos, captions, qa, identity, data_root):
    """Copy the training photos into data_root/<identity>/, drop copies without a buffalo_l face, write captions.json
    and additional_llava_vqa_data.json (Q&A keyed by the COPY's absolute path) with the name replaced by 'sks'.
    photos: {name: path}; captions: {name: [caption, ...]}; qa: {name: [[question, answer] x 9]}."""
    album = Path(data_root) / identity
    album.mkdir(parents=True, exist_ok=False)
    head = _head()
    kept, dropped = {}, []
    for name in sorted(photos, key=lambda n: (len(Path(n).stem), Path(n).stem)):
        dst = album / name
        shutil.copyfile(photos[name], dst)
        if head.extract_signal([dst]).get(dst) is None:
            dst.unlink()
            dropped.append(name)
            continue
        kept[name] = [neutralize(c, identity) for c in captions[name]]
    (album / 'captions.json').write_text(json.dumps(kept, indent=4))
    vqa = {str(album / n): [[neutralize(q, identity), neutralize(a, identity)] for q, a in qa[n]] for n in kept}
    (album / 'additional_llava_vqa_data.json').write_text(json.dumps(vqa, indent=4, sort_keys=True))
    return kept, dropped


def training_config(identity, work, batch_size, seed=SEED):
    rows = dict(concept_name=identity, concept_identifier=NEUTRAL, concept_type='PERSON', vlm_type='LLAVA',
                personalization_task='VQA', output_root=str(Path(work) / 'out'), data_root=str(Path(work) / 'data'),
                concept_head_path='models', threshold=THRESHOLD, optimization_steps=RECIPE['optimization_steps'],
                learning_rate=RECIPE['learning_rate'], batch_size=batch_size, reg_lambda=RECIPE['reg_lambda'],
                save_interval=RECIPE['save_interval'], val_interval=RECIPE['val_interval'], seed=seed, device='cuda',
                torch_dtype='float32', face_head='buffalo_l')
    return ''.join(f'{k}: {v}\n' for k, v in rows.items())


def train(identity, photos, captions, qa, work, python=sys.executable, seed=SEED):
    """Train one concept; returns its checkpoint folder (None when UNTRAINABLE). work/CONCEPT.json records the kept
    and dropped photos, the status and, when MyVLM refused and the refusal rule was used, its SKIP_RULE record."""
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    kept, dropped = build_album(photos, captions, qa, identity, work / 'data')
    record = dict(identity=identity, kept=list(kept), dropped=dropped)
    if not kept:
        (work / 'CONCEPT.json').write_text(json.dumps(dict(record, status='UNTRAINABLE',
                                                           reason='no training photo with a buffalo_l face'), indent=1))
        return None
    (work / 'config.yaml').write_text(training_config(identity, work, min(RECIPE['batch_size'], len(kept)), seed))
    with (work / 'train.log').open('w') as log:
        code = subprocess.run([python, '-u', str(MYVLM_DIR / 'train_vqa_fixed.py'), '--config_path',
                               str(work / 'config.yaml')], cwd=str(MYVLM_DIR), env=_env(), stdout=log,
                              stderr=subprocess.STDOUT).returncode
    log_text = (work / 'train.log').read_text(errors='replace')
    skip = [json.loads(line[len('SKIP_RULE '):]) for line in log_text.splitlines() if line.startswith('SKIP_RULE {')]
    if skip:
        record['skip_rule'] = skip[-1]
    if code != 0:
        reasons = [line.split(' ', 1)[1] for line in log_text.splitlines() if line.startswith('SKIP_RULE_UNTRAINABLE ')]
        if not reasons:
            raise RuntimeError(f'MyVLM training failed (exit {code}); see {work / "train.log"}')
        (work / 'CONCEPT.json').write_text(json.dumps(dict(record, status='UNTRAINABLE', reason=reasons[-1]), indent=1))
        return None
    ckpt = work / 'out' / identity / f'seed_{seed}'
    if not (ckpt / 'concept_embeddings_llava_vqa.pt').is_file():
        raise RuntimeError(f'MyVLM training finished without {ckpt / "concept_embeddings_llava_vqa.pt"}')
    (work / 'CONCEPT.json').write_text(json.dumps(dict(record, status='TRAINED', checkpoint_dir=str(ckpt)), indent=1))
    return ckpt


def infer(identity, checkpoint_dir, image_paths, out, python=sys.executable):
    """MyVLM inference of one concept on a list of photos -> {path: raw answer}."""
    import yaml
    out = Path(out).resolve()
    image_paths = [str(Path(p).resolve()) for p in image_paths]
    checkpoint_dir = concept_folder(checkpoint_dir, out / 'concept')
    cfg = dict(concept_name=identity, concept_identifier=NEUTRAL, concept_type='PERSON', vlm_type='LLAVA',
               personalization_task='VQA', image_paths=image_paths, checkpoint_path=str(checkpoint_dir),
               output_path=str(out / 'myvlm'), concept_head_path='models', seed=SEED, iterations=[ITERATION],
               face_head='buffalo_l', threshold=THRESHOLD, torch_dtype='float32', prompts=[PROMPT])
    (out / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    with (out / 'inference.log').open('w') as log:
        code = subprocess.run([python, '-B', str(MYVLM_DIR / 'infer_myvlm.py'), '--config_path',
                               str(out / 'config.yaml')], cwd=str(MYVLM_DIR), env=_env(), stdout=log,
                              stderr=subprocess.STDOUT).returncode
    if code != 0:
        raise RuntimeError(f'MyVLM inference failed (exit {code}); see {out / "inference.log"}')
    result = out / 'myvlm' / identity / 'inference_outputs' / f'seed_{SEED}' / 'inference_outputs_llava_vqa.json'
    block = json.loads(result.read_text())[f'iteration_{ITERATION}']
    prompt = PROMPT.format(concept=NEUTRAL)
    if set(block) != set(image_paths):
        raise RuntimeError('MyVLM inference output does not cover exactly the photos asked about')
    return {p: block[p][prompt] for p in block}


def gate_rows(checkpoint_dir, image_paths):
    """For each photo: min cosine distance of its buffalo_l faces to the concept keys, and whether the gate fires."""
    import torch
    import torch.nn.functional as F
    head = _head()
    image_paths = [str(Path(p).resolve()) for p in image_paths]
    signals = head.extract_signal([Path(p) for p in image_paths])
    ck = Path(checkpoint_dir).resolve() / 'concept_embeddings_llava_vqa.pt'
    keys = F.normalize(torch.load(ck, map_location='cpu', weights_only=False)[ITERATION]['keys'].float(), dim=-1)
    rows = {}
    for p in image_paths:
        feat = signals[Path(p)]
        d = float((1 - F.normalize(feat.float(), dim=-1) @ keys.T).min()) if feat is not None else None
        rows[str(p)] = dict(distance=d, gate=d is not None and d <= THRESHOLD, no_face=feat is None)
    return rows


def score(identity, checkpoint_dir, photos_by_role, out, method=None):
    """photos_by_role: [(role, path)], role = 'clean' / 'absent' / <arm>. Writes out/records.jsonl.
    method: proactive only, the method whose protected album trained the scored concept."""
    from eval.semantic_parser import myvlm_recognised
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    photos_by_role = [(role, Path(p).resolve()) for role, p in photos_by_role]
    paths = [str(p) for _, p in photos_by_role]
    assert len(set(paths)) == len(paths), 'duplicate photo paths'
    answers = infer(identity, checkpoint_dir, paths, out)
    gates = gate_rows(checkpoint_dir, paths)
    rows = []
    with (out / 'records.jsonl').open('x') as f:
        for role, p in photos_by_role:
            raw = answers[str(p)]
            row = dict(identity=identity, method=method, role=role, image=str(p), raw=raw,
                       recognised=myvlm_recognised(raw, NEUTRAL), **gates[str(p)])
            f.write(json.dumps(row) + '\n')
            rows.append(row)
    return rows


def load_album_text(captions_json, qa_json):
    """captions.json {name: [caption]} and additional_llava_vqa_data.json {<any path>/<name>: [[q, a] x 9]}."""
    caps = json.loads(Path(captions_json).read_text())
    qa = {Path(k).name: v for k, v in json.loads(Path(qa_json).read_text()).items()}
    missing = sorted(set(caps) - set(qa))
    assert not missing, f'captioned photos without Q&A: {missing}'
    return caps, {n: qa[n] for n in caps}
