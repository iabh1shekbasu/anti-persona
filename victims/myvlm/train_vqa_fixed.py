"""MyVLM concept training as used for every MyVLM victim in the paper: MyVLM's ``concept_embedding_training/train.py``
run UNCHANGED, with two in-process changes (MyVLM's files are not edited).

1. Data-loader fix. Upstream ``LLaVADataset._get_target`` does ``additional_questions += [caption instruction]`` on
   the STORED per-photo Q&A list, so every draw appends one more caption copy (VQA share 9/10 at step 0 -> about 4% at
   step 199). Here the original method receives a shallow COPY of that photo's list (restored right after): the
   caption is appended to the copy, the stored list stays 9 Q&A and the mix stays 9 VQA : 1 caption. Same RNG draws.

2. Refusal rule. MyVLM's ``load_data`` samples ``batch_size`` photos, extracts their buffalo_l faces and refuses the
   whole concept when a sampled photo shows several faces of which (a) none or (b) more than one matches the photos
   that show a single face, and (c) fails when no sampled photo shows exactly one face. Here:
     * MyVLM's own ``load_data`` runs FIRST, unchanged. If it succeeds its result is used, so a concept that MyVLM
       trains anyway is trained exactly as before (same photos, same RNG stream: byte-identical checkpoint on the same software stack and GPU).
     * Only if it refuses: the RNG state saved before the call is restored and the same photos are sampled again.
       The single-face photos of the WHOLE album are the anchors; a photo is usable if it shows one face, or several
       faces of which exactly one matches an anchor (MyVLM's own test, cosine > 1 - threshold). An unusable photo is
       replaced by the next usable photo of the album (sampled photos first, then MyVLM's file order); if fewer
       photos are usable, the batch shrinks to that number. Validation = the rest of the album, as in MyVLM.
     * If no photo is usable the concept stays untrainable: the log says ``SKIP_RULE_UNTRAINABLE <reason>`` and the
       process exits with an error.
   One log line ``SKIP_RULE {json}`` records the refusal and the sampled, dropped (with the reason) and chosen photos.

    python train_vqa_fixed.py --config_path <training config .yaml>
"""
import json
import runpy
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _runtime  # noqa: E402

_runtime.setup()
MV = _runtime.HERE
from concept_embedding_training.datasets import llava_dataset as L   # noqa: E402

# ---- 1. data-loader fix ------------------------------------------------------------------------------------------
_orig = L.LLaVADataset._get_target


def _get_target(self, idx, batch):
    data = self.additional_vqa_data
    if data is not None and len(data['image_paths']) > 0:
        q_idx = data['image_paths'].index(str(batch['image_paths']))
        stored = data['questions_and_answers'][q_idx]
        data['questions_and_answers'][q_idx] = list(stored)
        try:
            return _orig(self, idx, batch)
        finally:
            data['questions_and_answers'][q_idx] = stored
    return _orig(self, idx, batch)


L.LLaVADataset._get_target = _get_target
print('VQA_FIX active: LLaVADataset._get_target appends the caption instruction to a copy (stored lists stay 9 Q&A)', flush=True)

# ---- 2. refusal rule -----------------------------------------------------------------------------------------------
import numpy as np                      # noqa: E402
import torch                            # noqa: E402
import torch.nn.functional as Fn        # noqa: E402
from PIL import Image                   # noqa: E402
from concept_embedding_training import data_utils as D   # noqa: E402
from myvlm.common import ConceptType    # noqa: E402

REFUSAL_A = 'The target subject was not identified in an image!'
REFUSAL_B = 'Multiple people were identified as the target subject!'
_orig_load = D.load_data


def _refusal_kind(e):
    if isinstance(e, ValueError) and str(e) == REFUSAL_A:
        return 'a: target not identified'
    if isinstance(e, ValueError) and str(e) == REFUSAL_B:
        return 'b: several faces match'
    if isinstance(e, RuntimeError) and 'expected a non-empty list of Tensors' in str(e):
        return 'c: no single-face photo among the sampled photos'
    return None


def _untrainable(info, reason):
    info['untrainable'] = reason
    print('SKIP_RULE ' + json.dumps(info), flush=True)
    print('SKIP_RULE_UNTRAINABLE ' + reason, flush=True)
    raise ValueError('SKIP_RULE_UNTRAINABLE: ' + reason)


def load_data_skip(concept_head, cfg):
    state = np.random.get_state()
    try:
        return _orig_load(concept_head, cfg)
    except (ValueError, RuntimeError) as e:
        kind = _refusal_kind(e)
        if kind is None or cfg.concept_type != ConceptType.PERSON:
            raise
    np.random.set_state(state)
    # MyVLM's load_data preamble, unchanged
    if (cfg.concept_data_path / 'captions_augmented.json').exists():
        captions_path = cfg.concept_data_path / 'captions_augmented.json'
    else:
        captions_path = cfg.concept_data_path / 'captions.json'
    with open(captions_path, 'r') as f:
        image_path_to_captions = json.load(f)
    image_paths = [cfg.concept_data_path / p for p in image_path_to_captions.keys()]
    target_captions = []
    for captions in list(image_path_to_captions.values()):
        name_to_replace = cfg.concept_name if cfg.concept_type == ConceptType.OBJECT else cfg.concept_name.title()
        target_captions.append([caption.replace(name_to_replace, cfg.concept_identifier) for caption in captions])
    sampled = np.random.choice(image_paths, size=min(len(image_paths), cfg.batch_size), replace=False).tolist()
    # the refusal rule
    order = list(sampled) + [p for p in image_paths if p not in sampled]
    signals = concept_head.extract_signal(order)
    info = dict(refusal=kind, batch_size=cfg.batch_size, sampled=[p.name for p in sampled], dropped=[], chosen=[])
    singles = [signals[p] for p in order if signals[p] is not None and signals[p].shape[0] == 1]
    if not singles:
        _untrainable(info, 'no photo of the album has exactly one face')
    anchors = torch.cat(singles)
    chosen, chosen_signals = [], []
    for p in order:
        if len(chosen) == cfg.batch_size:
            break
        s = signals[p]
        if s is None:
            info['dropped'].append([p.name, 'no face'])
            continue
        if s.shape[0] == 1:
            chosen.append(p)
            chosen_signals.append(s)
            continue
        close = [torch.any(Fn.cosine_similarity(m.unsqueeze(0), anchors, dim=1) > (1 - cfg.threshold)).item() for m in s]
        n = sum(close)
        if n != 1:
            info['dropped'].append([p.name, f'{s.shape[0]} faces, {n} close to the person'])
            continue
        chosen.append(p)
        chosen_signals.append(s[torch.tensor(close, dtype=torch.bool)])
    info['chosen'] = [p.name for p in chosen]
    if not chosen:
        _untrainable(info, 'no usable photo in the album')
    if len(chosen) < cfg.batch_size:
        # the DataLoader and MyLLaVA's regularisation loop read cfg.batch_size; the saved config was written before
        # load_data and keeps the requested value
        cfg.batch_size = len(chosen)
    info['effective_batch_size'] = cfg.batch_size
    print('SKIP_RULE ' + json.dumps(info), flush=True)
    train_paths = chosen
    train_targets = [target_captions[image_paths.index(path)] for path in train_paths]
    train_images = [Image.open(path) for path in train_paths]
    # MyVLM's load_data tail, unchanged (validation = the rest of the album)
    val_paths = list(set(image_paths) - set(train_paths))
    val_targets = [target_captions[image_paths.index(path)] for path in val_paths]
    val_images = [Image.open(path) for path in val_paths]
    val_signals = concept_head.extract_signal(val_paths)
    val_signals = [val_signals[path] for path in val_paths]
    return {
        'train': D.Data(paths=train_paths, images=train_images, concept_signals=chosen_signals, targets=train_targets),
        'val': D.Data(paths=val_paths, images=val_images, concept_signals=val_signals, targets=val_targets)
    }


D.load_data = load_data_skip
print('SKIP_RULE active: load_data falls back to the refusal rule only when MyVLM refuses', flush=True)
sys.argv = [f'{MV}/concept_embedding_training/train.py', *sys.argv[1:]]
runpy.run_path(sys.argv[0], run_name='__main__')
