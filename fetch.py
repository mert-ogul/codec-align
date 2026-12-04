"""Write the Hugging Face copies of ESC-50 and RAVDESS that nactal captions into the layout data.py reads.

The wav files are written byte for byte as stored on the hub, so the codecs encode the audio the captions describe.
"""
import argparse
import csv
from pathlib import Path

from datasets import Audio, load_dataset


def hub(repo, revision):
    """The one train split at the revision nactal's config pins, with the audio left as the stored file bytes."""
    return load_dataset(repo, revision=revision, split="train").cast_column("audio", Audio(decode=False))


ESC50_COLUMNS = ["filename", "fold", "target", "category", "esc10", "src_file", "take"]  # official esc50.csv order


def esc50(root):
    rows = hub("ashraq/esc50", "e3e2a63ffff66b9a9735524551e3818e96af03ee")
    audio, meta = root / "ESC-50-master/audio", root / "ESC-50-master/meta"
    audio.mkdir(parents=True, exist_ok=True)
    meta.mkdir(parents=True, exist_ok=True)
    with open(meta / "esc50.csv", "w", newline="") as f:
        out = csv.DictWriter(f, ESC50_COLUMNS)
        out.writeheader()
        for r in rows:
            (audio / r["filename"]).write_bytes(r["audio"]["bytes"])
            out.writerow({k: r[k] for k in ESC50_COLUMNS})


# xbgoose/ravdess has no file names, so they are rebuilt from its metadata the way nactal does: a value's place in
# its list, counted from 1, is its code in the RAVDESS file name.
RAVDESS_CODES = {
    "emotion": ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"],
    "emotional_intensity": ["normal", "strong"],
    "statement": ["Kids are talking by the door", "Dogs are sitting by the door"],
    "repetition": ["1st repetition", "2nd repetition"],
}


def ravdess(root):
    rows = hub("xbgoose/ravdess", "a4a6c53ad083c4f16e92d1625e99113effe7569d")
    names = set()
    for r in rows:
        codes = [RAVDESS_CODES[k].index(r[k]) + 1 for k in RAVDESS_CODES] + [r["actor"]]
        name = "03-01-" + "-".join(f"{c:02d}" for c in codes) + ".wav"  # 03-01: audio-only speech
        path = root / f"RAVDESS/Actor_{r['actor']:02d}" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r["audio"]["bytes"])
        names.add(name)
    assert len(names) == len(rows), "two rows got the same file name"


FETCH = {"esc50": esc50, "ravdess": ravdess}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="esc50", choices=list(FETCH))
    p.add_argument("--data", type=Path, default=Path("/workspace/data"))
    a = p.parse_args()
    FETCH[a.dataset](a.data)


if __name__ == "__main__":
    main()
