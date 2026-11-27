import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LLMS = {
    "qwen": "Qwen/Qwen2.5-1.5B-Instruct",
    "smol": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
}


def load(name):
    tok = AutoTokenizer.from_pretrained(LLMS[name], padding_side="right")
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(LLMS[name], dtype=torch.bfloat16).cuda().eval()
    return tok, model.requires_grad_(False)


@torch.inference_mode()
def embed(tok, model, texts, batch=256):
    """Token mean of every layer's hidden state, (texts, layers + 1, hidden) float16. None gives a NaN row."""
    cfg = model.config
    out = torch.full((len(texts), cfg.num_hidden_layers + 1, cfg.hidden_size), torch.nan, dtype=torch.float16)
    have = [i for i, t in enumerate(texts) if t]
    for j in range(0, len(have), batch):
        idx = have[j:j + batch]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        hs = torch.stack(model(**enc, output_hidden_states=True).hidden_states, 1).float()
        m = enc.attention_mask[:, None, :, None]
        out[idx] = ((hs * m).sum(2) / m.sum(2)).half().cpu()
    return out


def caption_features(tok, model, ds):
    first = [c[0] if c else None for c in ds.captions]
    second = [c[1] if len(c) > 1 else None for c in ds.captions]
    classes = [f"the sound of {c}" for c in ds.classes]
    return {"cap1": embed(tok, model, first), "cap2": embed(tok, model, second), "class": embed(tok, model, classes)}
