import numpy as np
import soundfile as sf
import soxr
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import DacModel, MimiModel, XcodecModel

from data import WIN


def _dac(m, x):
    return m.encode(x).quantized_representation  # all 12 levels


def _xcodec(m, x):
    codes = m.encode(x, bandwidth=4.0).audio_codes  # 8 levels
    return m.quantizer.decode(codes.transpose(0, 1))  # the quantizer wants (levels, batch, frames)


def _mimi(m, x):
    return m.quantizer.decode(m.encode(x, num_quantizers=8).audio_codes)  # 8 levels, as Moshi uses


# name: (checkpoint, model class, sample rate, frames per second, waveform -> quantized latent)
CODECS = {
    "dac": ("descript/dac_16khz", DacModel, 16000, 50, _dac),
    "xcodec": ("hf-audio/xcodec-hubert-general", XcodecModel, 16000, 50, _xcodec),
    "mimi": ("kyutai/mimi", MimiModel, 24000, 12.5, _mimi),
}


@torch.inference_mode()
def encode(name, paths, batch=32):
    """Quantized latent of every clip as (clips, frames, dim) float16, with frame counts."""
    ckpt, cls, sr, fps, fn = CODECS[name]
    model = cls.from_pretrained(ckpt).cuda().eval()
    by_len = {}  # equal-length clips share a batch, so no padding reaches the codec
    for i, p in enumerate(paths):
        by_len.setdefault(sf.info(p).frames, []).append(i)
    out = [None] * len(paths)
    for idx in by_len.values():
        for j in range(0, len(idx), batch):
            b = idx[j:j + batch]
            wavs = [sf.read(paths[i], dtype="float32", always_2d=True) for i in b]
            x = np.stack([soxr.resample(w.mean(1), s, sr) for w, s in wavs])
            z = fn(model, torch.from_numpy(x).cuda()[:, None])
            for i, zi in zip(b, z.transpose(1, 2).half().cpu()):
                out[i] = zi
    return {"z": pad_sequence(out, batch_first=True), "n": torch.tensor([len(z) for z in out]), "fps": fps}


def pool(lat, keep):
    """Mean latent over the frames that fall in non-silent 80 ms windows."""
    fpw = round(lat["fps"] * WIN)
    out = []
    for z, n, k in zip(lat["z"], lat["n"].tolist(), keep):
        w = np.minimum(np.arange(n) // fpw, len(k) - 1)
        out.append(z[:n][torch.from_numpy(k[w])].float().mean(0))
    return torch.stack(out).numpy()
