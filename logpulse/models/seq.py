"""Sequence models (PyTorch): BiLSTM + attention classifier and a DeepLog next-event LSTM."""
import numpy as np
import torch
import torch.nn as nn


class BiLSTMAttn(nn.Module):
    def __init__(self, vocab, emb=32, hid=64, extra=0):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hid, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hid, 1)
        self.head = nn.Sequential(nn.Linear(2 * hid + extra, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 1))

    def forward(self, x, extra=None):
        h, _ = self.lstm(self.emb(x))
        s = self.att(h).squeeze(-1).masked_fill(x == 0, -1e9)
        a = torch.softmax(s, dim=1)
        ctx = (h * a.unsqueeze(-1)).sum(1)
        if extra is not None:
            ctx = torch.cat([ctx, extra], 1)
        return self.head(ctx).squeeze(-1), a


class DeepLog(nn.Module):
    def __init__(self, vocab, emb=32, hid=64):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hid, num_layers=2, batch_first=True)
        self.out = nn.Linear(hid, vocab)

    def forward(self, x):
        h, _ = self.lstm(self.emb(x))
        return self.out(h)


def pad(seqs, maxlen):
    X = np.zeros((len(seqs), maxlen), dtype=np.int64)
    for i, s in enumerate(seqs):
        s = s[:maxlen]
        X[i, :len(s)] = s
    return X


def predict_batches(model, X, extra=None, bs=4096):
    model.eval(); out, att = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            e = None if extra is None else torch.tensor(extra[i:i + bs])
            lo, a = model(torch.tensor(X[i:i + bs]), e)
            out.append(torch.sigmoid(lo).numpy()); att.append(a.numpy())
    return np.concatenate(out), np.concatenate(att)


def train_classifier(model, X, y, Xv, yv, epochs=4, bs=512, lr=2e-3, extra=None, extra_v=None, log=print):
    from sklearn.metrics import average_precision_score
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    pos_w = torch.tensor((len(y) - y.sum()) / max(y.sum(), 1) ** 1.0).clamp(max=10.0)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train(); idx = np.random.permutation(len(X))
        for i in range(0, len(X), bs):
            b = idx[i:i + bs]
            e = None if extra is None else torch.tensor(extra[b])
            lo, _ = model(torch.tensor(X[b]), e)
            loss = lossf(lo, torch.tensor(y[b], dtype=torch.float32))
            opt.zero_grad(); loss.backward(); opt.step()
        pv, _ = predict_batches(model, Xv, extra_v)
        ap = average_precision_score(yv, pv)
        log(f"  epoch {ep + 1}: val PR-AUC {ap:.4f}")
        if ap > best:
            best, best_state = ap, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model
