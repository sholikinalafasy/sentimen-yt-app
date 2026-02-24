from __future__ import annotations
from typing import List, Dict, Tuple, Optional
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def get_device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

def load_classifier(model_name_or_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path)
    return tokenizer, model

def _label_mapping_from_config(model) -> Dict[int, str]:
    cfg = getattr(model, "config", None)
    if cfg and getattr(cfg, "id2label", None):
        out = {}
        for k, v in cfg.id2label.items():
            try:
                out[int(k)] = str(v)
            except Exception:
                pass
        if out:
            return out
    # fallback (kalau id2label tidak ada)
    return {0: "negatif", 1: "netral", 2: "positif"}

@torch.inference_mode()
def predict_sentiment(
    texts: List[str],
    tokenizer,
    model,
    batch_size: int = 32,
    max_length: int = 128,
    device: Optional[torch.device] = None,
) -> Tuple[List[str], List[Dict[str, float]]]:
    if device is None:
        device = get_device()

    model = model.to(device)
    model.eval()

    id2label = _label_mapping_from_config(model)
    pred_labels: List[str] = []
    pred_probs: List[Dict[str, float]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        out = model(**enc)
        probs = F.softmax(out.logits, dim=-1).detach().cpu()

        for row in probs:
            best_id = int(torch.argmax(row).item())
            label = id2label.get(best_id, str(best_id))

            prob_dict: Dict[str, float] = {}
            row_list = row.tolist()
            for lid, p in enumerate(row_list):
                prob_dict[id2label.get(lid, str(lid))] = float(p)

            pred_labels.append(label)
            pred_probs.append(prob_dict)

    return pred_labels, pred_probs
