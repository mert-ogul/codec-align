import csv
import json
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

WIN = 0.08  # seconds; one bridge token per window, 12.5 per second


@dataclass
class Dataset:
    paths: list
    captions: list  # caption lists, empty for clips without captions
    labels: np.ndarray
    groups: np.ndarray
    classes: list
    test: np.ndarray  # True for held-out clips

    @property
    def class_groups(self):
        g = np.zeros(len(self.classes), int)
        g[self.labels] = self.groups
        return g


def esc50(root):
    root = Path(root)
    with open(root / "ESC-50-master/meta/esc50.csv") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["filename"])
    with open(root / "esc50-captions.json") as f:
        caps = {c["id"]: c["captions"] for c in json.load(f)}
    labels = np.array([int(r["target"]) for r in rows])
    names = {int(r["target"]): r["category"].replace("_", " ") for r in rows}
    return Dataset(
        paths=[root / "ESC-50-master/audio" / r["filename"] for r in rows],
        captions=[caps.get(r["filename"], []) for r in rows],
        labels=labels,
        groups=labels // 10,  # ESC-50 numbers its 5 categories in blocks of 10 classes
        classes=[names[i] for i in range(len(names))],
        test=np.array([r["fold"] == "5" for r in rows]),
    )


# RAVDESS emotion codes 01-08, all as adjectives ("disgust" becomes "disgusted"). The class names add "speech", so
# text.py's "the sound of {c}" and the bridge's label question read as plain English.
EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgusted", "surprised"]


def ravdess(root):
    root = Path(root)
    paths = sorted((root / "RAVDESS").glob("Actor_*/03-01-*.wav"))  # 03-01: audio-only speech
    with open(root / "ravdess-captions.json") as f:
        caps = {c["id"]: c["captions"] for c in json.load(f)}
    fields = [p.stem.split("-") for p in paths]  # modality, channel, emotion, intensity, statement, repetition, actor
    labels = np.array([int(f[2]) - 1 for f in fields])
    return Dataset(
        paths=paths,
        captions=[caps.get(p.name, []) for p in paths],
        labels=labels,
        groups=labels,  # RAVDESS has no grouping of its emotions, so each emotion is its own group
        classes=[f"{e} speech" for e in EMOTIONS],
        test=np.array([int(f[6]) >= 21 for f in fields]),  # actors 21-24: two male, two female
    )


DATASETS = {"esc50": esc50, "ravdess": ravdess}


def clip_info(paths):
    """Per clip: which 80 ms windows are not silent, the mean log-mel over them, and their total length."""
    keep, logmel, dur = [], [], []
    for p in paths:
        wav, sr = sf.read(p, dtype="float32", always_2d=True)
        hop = round(WIN * sr)
        wav = np.pad(wav.mean(1), (0, -len(wav) % hop))
        db = 10 * np.log10((wav.reshape(-1, hop) ** 2).mean(1) + 1e-10)
        k = db > db.max() - 40
        if k.sum() < 3:
            k[:] = True
        mel = librosa.feature.melspectrogram(y=wav, sr=sr, n_fft=hop, hop_length=hop, n_mels=64, center=False)
        keep.append(k)
        logmel.append(librosa.power_to_db(mel)[:, k].mean(1))
        dur.append(k.sum() * WIN)
    return {"keep": keep, "logmel": np.stack(logmel), "duration": np.array(dur)}
