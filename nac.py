from functools import cache, partial

import numpy as np
import soundfile as sf
import soxr
import torch
from huggingface_hub import snapshot_download
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoFeatureExtractor, AutoModel, MimiModel

from data import WIN


@cache
def extractor(ckpt):
    return AutoFeatureExtractor.from_pretrained(ckpt, trust_remote_code=True)


def _moss(m, x):
    x = x.repeat(1, 2, 1)  # it takes stereo; mono goes to both channels, as its model card does
    codes = m.encode(x, num_quantizers=12).audio_codes  # 12 of its 32 levels, as MOSS-TTS v1.5 uses
    return m.quantizer.decode_codes(codes)


def _load_qwen3_tts(ckpt):
    from qwen_tts import Qwen3TTSTokenizer  # needs its own environment, see README
    return Qwen3TTSTokenizer.from_pretrained(ckpt).model


def _qwen3_tts(m, x):
    x = x[:, 0]
    out = m.encode(x, padding_mask=torch.ones_like(x, dtype=torch.long))  # all 16 levels, as Qwen3-TTS uses
    return m.decoder.quantizer.decode(torch.stack(out.audio_codes).transpose(1, 2))  # as its decoder embeds them


def _load_mimo_audio(ckpt):
    import mimo_audio_tokenizer
    return mimo_audio_tokenizer.load_model(snapshot_download(ckpt)).bfloat16()  # its flash-attention needs bf16


def _mimo_audio(m, x):
    from mimo_audio_tokenizer import mel_spectrogram, padding
    mels, n = padding([mel_spectrogram(w, m.config) for w in x[:, 0].cpu()])
    codes, n, _ = m.encode(mels.cuda(), n.cuda(), n_q=8)  # 8 of its 20 levels, as MiMo-Audio uses
    return m.encoder.decode_vq(codes, n).transpose(1, 2)


def _mimi(m, x):
    return m.quantizer.decode(m.encode(x, num_quantizers=8).audio_codes)  # 8 levels, as Moshi uses


def _xcodec2(m, x):
    inputs = extractor(m.name_or_path)(list(x[:, 0].cpu().numpy()), sampling_rate=16000, return_tensors="pt")
    return m.encode(**inputs.to(m.device, m.dtype), output_latents=True).latents  # its single FSQ code per frame


def _xy(m, x):
    fe = extractor(m.name_or_path)
    features = fe(list(x.cpu()), sampling_rate=16000, return_attention_mask=True, return_tensors="pt")
    return m.encode(features).quantized_representation  # all 8 levels, as MOSS-TTSD uses


def _liquid(m, x):
    return m.quantizer.decode(m.encode(x[:, 0]).audio_codes)  # all 12 codebooks, as LFM3-Audio uses


hub_code = partial(AutoModel.from_pretrained, trust_remote_code=True)  # the model code comes with the checkpoint

# name: (checkpoint, loader, sample rate, frames per second, waveform -> quantized latent)
CODECS = {
    "moss": ("OpenMOSS-Team/MOSS-Audio-Tokenizer-v2", hub_code, 48000, 12.5, _moss),
    "qwen3_tts": ("Qwen/Qwen3-TTS-Tokenizer-12Hz", _load_qwen3_tts, 24000, 12.5, _qwen3_tts),
    "mimo_audio": ("XiaomiMiMo/MiMo-Audio-Tokenizer", _load_mimo_audio, 24000, 25, _mimo_audio),
    "mimi": ("kyutai/mimi", MimiModel.from_pretrained, 24000, 12.5, _mimi),
    "xcodec2": ("HKUSTAudio/xcodec2-hf", AutoModel.from_pretrained, 16000, 50, _xcodec2),
    "xy": ("OpenMOSS-Team/XY_Tokenizer_TTSD_V0_hf", hub_code, 16000, 12.5, _xy),
    "liquid": ("LiquidAI/Liquid-Codec", hub_code, 24000, 12.5, _liquid),
}


@torch.inference_mode()
def encode(name, paths, batch=32):
    """Quantized latent of every clip as (clips, frames, dim) float16, with frame counts."""
    ckpt, load, sr, fps, fn = CODECS[name]
    model = load(ckpt).cuda().eval()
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


def frames(lat, keep):
    """Latent frames of each clip that fall in non-silent 80 ms windows."""
    fpw = round(lat["fps"] * WIN)
    out = []
    for z, n, k in zip(lat["z"], lat["n"].tolist(), keep):
        w = np.minimum(np.arange(n) // fpw, len(k) - 1)
        out.append(z[:n][torch.from_numpy(k[w])])
    return out


def pool(lat, keep):
    """Mean latent over the frames that fall in non-silent 80 ms windows."""
    return torch.stack([f.float().mean(0) for f in frames(lat, keep)]).numpy()
