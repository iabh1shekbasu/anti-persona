"""Download and check the Yo'LLaVA authors' released concepts used for reactive Yo'LLaVA on the Yo'LLaVA dataset.

The paper scores the authors' ``best`` checkpoint (``best-token.pt``, ``best-lmhead.pt``) of the nine Yo'LLaVA-dataset
identities other than yuheng (yuheng uses our concept from anti-persona-checkpoints). The files are in the authors'
"pretrained concepts" Google Drive folder (github.com/WisconsinAIVision/YoLLaVA, folder
https://drive.google.com/drive/folders/1bqM5y0-Kw26R5T4kfaeUAZzeKqIdREdU, ``pretrained_concepts/<id>/``); every file is
checked against scripts/checksums/yollava_authors.sha256.

    python scripts/download_yollava_authors.py --out authors_concepts      # -> authors_concepts/<id>/best-*.pt
    python scripts/download_yollava_authors.py --out authors_concepts --check-only   # files downloaded by hand

Uses only the standard library (urllib; HTTPS_PROXY is honoured). If a network blocks this, download the 18 files by
hand from the folder above into <out>/<id>/ and run with --check-only.
"""
import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUMS = HERE / 'checksums' / 'yollava_authors.sha256'
DRIVE_IDS = {   # Google Drive file ids of pretrained_concepts/<id>/<file> in the authors' folder
    'ciin/best-token.pt': '1HBOskJKtJyeMyTtRaW8Dh3OlamBxnWu_', 'ciin/best-lmhead.pt': '1Lf1VQqzgpRu6ltLMouQP-qRrIq7BuHfT',
    'denisdang/best-token.pt': '1hKXAhprgnYrzWShLM6XiJqQgq1wzrUCZ',
    'denisdang/best-lmhead.pt': '1aZRwr4koxMHADjP3tgixxeRFbE85LFF8',
    'khanhvy/best-token.pt': '14-Gn05mgTiB4TSHqj27YxxP6Ndf0RZlp', 'khanhvy/best-lmhead.pt': '14x1paHRbjvO2feTBemKofqz8H2EL5aoP',
    'oong/best-token.pt': '1d6rb-VoqN-IIZbZXfppCLz1IXqr_LbCs', 'oong/best-lmhead.pt': '1Izp6d8ry-SFGME2oSUxYebenHDY7ohhB',
    'phuc-map/best-token.pt': '1UsJrD0J8Qis-RdMLlBKQYbIuLtth3By6',
    'phuc-map/best-lmhead.pt': '18W86CXQ7mOX9wZ3scINF5vrJ9sonytHj',
    'thao/best-token.pt': '1n9emqED8Ptt3Y9AcT3q57bgpLsG0ISOL', 'thao/best-lmhead.pt': '1x4UoUs-mCtLQfaJpR6IHveRsWZ9TzfoI',
    'thuytien/best-token.pt': '1DyDAMmxdRnGbalIEhYMv9fNTF9ibb9Ni',
    'thuytien/best-lmhead.pt': '1_oUt3E34dQEF9UdsxoP8oNRirOJLpnH8',
    'viruss/best-token.pt': '1aEvScR2vqHY2mr3wmNNNo1PNfP9PsuVX', 'viruss/best-lmhead.pt': '1MJiOu0kDj9djTLwF6qSRTqJo-2uun5xo',
    'willinvietnam/best-token.pt': '1RFw7iNEWnTrzHbkVM3fwBlLX4bnf_3s8',
    'willinvietnam/best-lmhead.pt': '1PfbfX32pSVjIi2jxToFgpDqBO0-89yw8',
}
URL = 'https://drive.usercontent.google.com/download?id={}&export=download&confirm=t'


def expected():
    rows = [line.split() for line in SUMS.read_text().splitlines() if line.strip()]
    return {name: digest for digest, name in rows}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    want, bad = expected(), []
    for name, digest in want.items():
        path = a.out / name
        if not a.check_only and not (path.is_file() and sha256(path) == digest):
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.part')
            with urllib.request.urlopen(URL.format(DRIVE_IDS[name]), timeout=120) as r, open(tmp, 'wb') as f:
                while block := r.read(1 << 20):
                    f.write(block)
            tmp.replace(path)
        ok = path.is_file() and sha256(path) == digest
        print(('OK  ' if ok else 'BAD ') + name, flush=True)
        if not ok:
            bad.append(name)
    if bad:
        sys.exit(f'{len(bad)} of {len(want)} files missing or with a wrong sha256')
    print(f'all {len(want)} files match scripts/checksums/yollava_authors.sha256')


if __name__ == '__main__':
    main()
