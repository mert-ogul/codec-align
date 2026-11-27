# Codec–text alignment, ESC-50

Training-free alignment scores between frozen audio codecs and frozen LLMs, then bridges trained between them.

```
python run.py audio      # codec latents, cached in work/esc50/audio/
python run.py text       # caption features, cached in work/esc50/text/
python run.py scores     # training-free scores -> work/esc50/scores.csv (CPU)
python run.py train      # bridges for every LLM -> work/esc50/<llm>/
python run.py compare    # scores next to trained results
```

`python check_metrics.py` compares metrics.py with ports of the reference code and with known values (CPU, about a minute).

Expected data layout under `--data` (default `/workspace/data`):

```
ESC-50-master/audio/*.wav
ESC-50-master/meta/esc50.csv
esc50-captions.json
```

To add a dataset, codec, LLM, metric or bridge, add one entry to `DATASETS` (data.py), `CODECS` (nac.py),
`LLMS` (text.py), `METRICS` (metrics.py) or `BRIDGES` (bridge.py).
