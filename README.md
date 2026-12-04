# Codec–text alignment, ESC-50 and RAVDESS

Training-free alignment scores between frozen audio codecs and frozen LLMs, then bridges trained between them.

```
python run.py audio      # codec latents, cached in work/esc50/audio/
python run.py text       # caption features, cached in work/esc50/text/
python run.py scores     # training-free scores -> work/esc50/scores.csv (GPU for RAVEL)
python run.py train      # bridges for every LLM -> work/esc50/<llm>/
python run.py compare    # scores next to trained results
```

Add `--dataset ravdess` to any step to run it on RAVDESS speech (results in work/ravdess/). Its test set is actors
21–24 (two male, two female); the other 20 actors train the bridges.

`python check_metrics.py` compares metrics.py with ports of the reference code and with known values (CPU, about a minute).

Expected data layout under `--data` (default `/workspace/data`):

```
ESC-50-master/audio/*.wav
ESC-50-master/meta/esc50.csv
esc50-captions.json
RAVDESS/Actor_*/03-01-*.wav
ravdess-captions.json
```

`python fetch.py --dataset esc50` and `python fetch.py --dataset ravdess` write the audio (and esc50.csv) from the
Hugging Face copies nactal captions, `ashraq/esc50` and `xbgoose/ravdess`, at the revisions its configs pin. The wav
files are the bytes stored there, so the codecs encode the same audio the captions describe. xbgoose/ravdess has no
file names, so fetch.py rebuilds them from its metadata the way nactal does. Cached latents are not redone when the
audio changes, so delete `work/<dataset>/` if it was built from other copies.

The caption files come from nactal's grounded captioner, run from the nactal repo in its own environment (it pins
torch 2.9.1 and transformers 5.6.0):

```
nactal caption-study --config configs/esc50.yaml     # -> outputs/esc50-caption-study/captions.json
nactal caption-study --config configs/ravdess.yaml   # -> outputs/ravdess-caption-study-20261129/captions.json
```

Copy each `captions.json` here as `esc50-captions.json` and `ravdess-captions.json`. Their ids are the file names
the loaders look up. The scores step skips clips with fewer than two captions, and clips with none get label-only
training.

Codecs that need more than requirements.txt:

- `xcodec2` needs torchaudio, which the PyTorch images already have.
- `mimo_audio` needs its package with flash-attn, which its encoder uses:
  `git clone https://github.com/XiaomiMiMo/MiMo-Audio-Tokenizer`, then `pip install -e "MiMo-Audio-Tokenizer[flash]"`.
- `qwen3_tts` needs the `qwen-tts` package, which pins transformers 4.57.3 while `xcodec2` and `liquid` need 5.19 or
  newer. Encode it in a second environment (`pip install -r requirements.txt`, then `pip install qwen-tts`) with
  `python run.py audio --codecs qwen3_tts`. The cached latents then work in the main environment.

To add a dataset, codec, LLM, metric or bridge, add one entry to `DATASETS` (data.py), `CODECS` (nac.py),
`LLMS` (text.py), `METRICS` (metrics.py) or `BRIDGES` (bridge.py).
