from __future__ import annotations

import json
from pathlib import Path

from ssearch.data import ROOT, load_split
from ssearch.local_model import resolve_model
from ssearch.metrics import gain

MODEL_DIR = ROOT / "models" / "esci-minilm-ce"
BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def train_pairs(rows: list[dict], max_pairs: int | None = None) -> list[tuple[str, str, float]]:
    pairs: list[tuple[str, str, float]] = []
    for row in rows:
        query = row["query"]
        for item in row["products"]:
            pairs.append((query, item["text"], float(gain(item["label"]))))
            if max_pairs is not None and len(pairs) >= max_pairs:
                return pairs
    return pairs


def finetune(
    n_queries: int | None = 4000,
    epochs: int = 1,
    batch_size: int = 16,
    max_length: int = 128,
    lr: float = 7e-6,
    max_pairs: int | None = 80000,
    out_dir: Path | None = None,
) -> dict:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dest = out_dir or MODEL_DIR
    dest.mkdir(parents=True, exist_ok=True)
    rows = load_split("train", n_queries=n_queries)
    pairs = train_pairs(rows, max_pairs=max_pairs)
    if not pairs:
        raise RuntimeError("No ESCI train pairs with titles")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = resolve_model(BASE_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=1)
    model.to(device)
    model.train()

    class PairSet(Dataset):
        def __len__(self):
            return len(pairs)

        def __getitem__(self, idx):
            query, text, label = pairs[idx]
            encoded = tokenizer(
                query,
                text,
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt",
            )
            item = {key: value.squeeze(0) for key, value in encoded.items()}
            item["labels"] = torch.tensor(label, dtype=torch.float32)
            return item

    loader = DataLoader(PairSet(), batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()
    history = []
    for epoch in range(1, epochs + 1):
        losses = []
        for step, batch in enumerate(loader, start=1):
            labels = batch.pop("labels").to(device)
            inputs = {key: value.to(device) for key, value in batch.items()}
            logits = model(**inputs).logits.squeeze(-1)
            loss = loss_fn(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
            if step % 200 == 0:
                print(f"epoch {epoch} step {step}/{len(loader)} mse {sum(losses[-200:]) / 200:.4f}", flush=True)
        mean_loss = sum(losses) / max(len(losses), 1)
        history.append({"epoch": epoch, "mse": round(mean_loss, 4)})
        print(f"epoch {epoch}/{epochs} mse {mean_loss:.4f}", flush=True)
    model.save_pretrained(dest)
    tokenizer.save_pretrained(dest)
    report = {
        "base_model": BASE_MODEL,
        "out_dir": str(dest),
        "device": str(device),
        "n_queries": len(rows),
        "n_pairs": len(pairs),
        "epochs": epochs,
        "batch_size": batch_size,
        "max_length": max_length,
        "lr": lr,
        "loss": "MSE on ESCI Task 1 gains E=1.0 S=0.1 C=0.01 I=0.0",
        "history": history,
    }
    (dest / "train_meta.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
