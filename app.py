"""
╔══════════════════════════════════════════════════════════════╗
║  HinSentX — Hinglish Sentiment Analysis                     ║
║  M.Tech AI Project · Jain University · 2026                 ║
║  Single file. Run:  streamlit run app.py                    ║
╚══════════════════════════════════════════════════════════════╝
"""

# ─── IMPORTS ──────────────────────────────────────────────────────────────────
import streamlit as st
import os, json, re, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import BertTokenizer, BertModel, get_linear_schedule_with_warmup
from sklearn.metrics import (classification_report, confusion_matrix,
                              f1_score, accuracy_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
warnings.filterwarnings("ignore")

# ─── PAGE CONFIG  (MUST be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="HinSentX | Hinglish Sentiment AI",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@600;800&family=JetBrains+Mono:wght@400;500&display=swap');
.big-title{font-family:'Syne',sans-serif;font-size:2.6rem;font-weight:800;
  background:linear-gradient(120deg,#4F8EF7,#8B5CF6,#EC4899);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;margin:0;}
.sub-title{color:#888;font-size:.95rem;margin-top:4px;margin-bottom:1.5rem;}
.badge-pos{background:#dcfce7;color:#166534;padding:3px 10px;border-radius:20px;font-size:.8rem;font-weight:600;}
.badge-neg{background:#fee2e2;color:#991b1b;padding:3px 10px;border-radius:20px;font-size:.8rem;font-weight:600;}
.badge-neu{background:#fef9c3;color:#854d0e;padding:3px 10px;border-radius:20px;font-size:.8rem;font-weight:600;}
.model-box{border:1px solid #e2e8f0;border-radius:14px;padding:20px;margin-top:6px;background:#fafbff;}
.trans-chip{display:inline-block;background:#ede9fe;color:#5b21b6;border-radius:6px;padding:1px 7px;font-family:'JetBrains Mono',monospace;font-size:.78rem;margin:2px;}
.trans-arrow{color:#6366f1;font-weight:bold;margin:0 4px;}
.status-ok{color:#16a34a;font-weight:600;}
.status-no{color:#dc2626;font-weight:600;}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════════
class CFG:
    BASE_MODEL   = "bert-base-multilingual-cased"
    MAX_LEN      = 64
    BATCH_SIZE   = 16
    LR           = 2e-5
    DROPOUT      = 0.3
    LEXICON_DIM  = 3
    HIDDEN_DIM   = 128
    NUM_CLASSES  = 3
    SEED         = 42
    DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
    MBERT_PT     = "models/mbert_model.pt"
    HYBRID_PT    = "models/hybrid_model.pt"
    METRICS_JSON = "models/training_metrics.json"
    DATA_CSV     = "data/hinglish_semeval.csv"
    LABEL_MAP    = {"Positive": 0, "Negative": 1, "Neutral": 2}
    ID2LABEL     = {0: "Positive", 1: "Negative", 2: "Neutral"}

torch.manual_seed(CFG.SEED)
np.random.seed(CFG.SEED)
os.makedirs("models", exist_ok=True)
os.makedirs("data",   exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TRANSLITERATION NORMALIZER  +  HINDI LEXICON
# ══════════════════════════════════════════════════════════════════════════════
# Romanized Hindi spelling variants → canonical form
# WHY: mBERT sees "accha" / "achha" / "acha" as DIFFERENT subwords.
#      After normalization, all three become "achha" → consistent embedding.
TRANS_MAP = {
    "accha":"achha","acha":"achha","achaa":"achha","achcha":"achha","achhi":"achha",
    "badhia":"badhiya","badhiaa":"badhiya","badiya":"badhiya","badhiyan":"badhiya",
    "shandar":"shandaar","shaandar":"shandaar",
    "jabardast":"zabardast","zabardust":"zabardast","jabardust":"zabardast",
    "kamal":"kamaal","kamall":"kamaal",
    "masst":"mast","maast":"mast",
    "saahi":"sahi","sahii":"sahi",
    "bhaut":"bahut","bohot":"bahut","bohat":"bahut","bhot":"bahut","bht":"bahut",
    "bahoot":"bahut","bahooot":"bahut",
    "bakwaas":"bakwas","bakvas":"bakwas","bakvwas":"bakwas",
    "bekaar":"bekar","bekaaar":"bekar",
    "buraa":"bura","buura":"bura",
    "faltoo":"faltu","faltuu":"faltu","phaltoo":"faltu",
    "gandaa":"ganda","gaanda":"ganda","ghanda":"ganda",
    "wahiyaat":"wahiyat","waahiyat":"wahiyat",
    "nahin":"nahi","nhi":"nahi","nhii":"nahi",
    "matt":"mat","mtt":"mat",
    "thodi":"thoda","thora":"thoda","thori":"thoda",
    "bilkull":"bilkul","blkl":"bilkul",
    "jyada":"zyada","ziada":"zyada","jiyada":"zyada",
    "ekdum":"bilkul",
}

# Canonical word → sentiment score  (−1.0 … +1.0)
LEXICON = {
    "achha":1.0, "shandaar":1.0, "zabardast":1.0, "kamaal":1.0,
    "badhiya":0.9,"mast":0.8,    "sahi":0.7,      "loved":0.9,
    "amazing":0.9,"great":0.9,   "superb":1.0,    "fantastic":0.9,
    "brilliant":0.9,"excellent":0.9,"wonderful":0.9,"nice":0.6,
    "good":0.7,  "best":0.9,     "love":0.8,      "bahut":0.1,
    "bilkul":0.1,"zyada":0.1,    "ekdum":0.2,
    "bakwas":-1.0,"bekar":-0.9,  "bura":-0.8,     "faltu":-0.8,
    "ganda":-0.9,"wahiyat":-1.0, "boring":-0.7,   "worst":-1.0,
    "waste":-0.8,"terrible":-0.9,"horrible":-1.0, "pathetic":-0.9,
    "bad":-0.7,  "hate":-0.9,    "awful":-0.9,    "useless":-0.8,
    "nahi":-0.3, "mat":-0.2,
}


def clean_text(text: str) -> str:
    t = str(text).lower()
    t = re.sub(r"http\S+|www\S+", " ", t)
    t = re.sub(r"@\w+", " ", t)
    t = re.sub(r"#(\w+)", r"\1", t)
    t = re.sub(r"[^\w\s!?.,']", " ", t)
    t = re.sub(r"(.)\1{3,}", r"\1\1", t)
    return re.sub(r"\s+", " ", t).strip()


def transliterate_normalize(text: str):
    """Returns (normalized_text, {original_token: canonical_form})."""
    tokens = clean_text(text).split()
    norm, changes = [], {}
    for tok in tokens:
        can = TRANS_MAP.get(tok, tok)
        if can != tok:
            changes[tok] = can
        norm.append(can)
    return " ".join(norm), changes


def get_lex_features(text: str) -> np.ndarray:
    """Compute [pos_score, neg_score, compound] from Hindi-English lexicon."""
    tokens = text.lower().split()
    pos = sum(LEXICON.get(t, 0) for t in tokens if LEXICON.get(t, 0) > 0)
    neg = sum(abs(LEXICON.get(t, 0)) for t in tokens if LEXICON.get(t, 0) < 0)
    n   = len(tokens) + 1e-8
    compound = (pos - neg) / (pos + neg + 1e-8)
    return np.array([pos / n, neg / n, compound], dtype=np.float32)


# ══════════════════════════════════════════════════════════════════════════════
#  MODELS
# ══════════════════════════════════════════════════════════════════════════════
class VanillaMBERT(nn.Module):
    """Baseline — plain mBERT fine-tune. No transliteration. No lexicon."""
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained(CFG.BASE_MODEL)
        self.clf  = nn.Sequential(
            nn.Dropout(CFG.DROPOUT),
            nn.Linear(768, CFG.HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(CFG.DROPOUT),
            nn.Linear(CFG.HIDDEN_DIM, CFG.NUM_CLASSES),
        )
    def forward(self, ids, mask, lx=None):
        return self.clf(self.bert(input_ids=ids, attention_mask=mask).pooler_output)


class HybridHinSentX(nn.Module):
    """Proposed — mBERT + transliteration normalization + Hindi lexicon features."""
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained(CFG.BASE_MODEL)
        self.clf  = nn.Sequential(
            nn.Dropout(CFG.DROPOUT),
            nn.Linear(768 + CFG.LEXICON_DIM, CFG.HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(CFG.DROPOUT),
            nn.Linear(CFG.HIDDEN_DIM, CFG.NUM_CLASSES),
        )
    def forward(self, ids, mask, lx):
        emb = self.bert(input_ids=ids, attention_mask=mask).pooler_output
        return self.clf(torch.cat([emb, lx], dim=1))


# ══════════════════════════════════════════════════════════════════════════════
#  DATASET
# ══════════════════════════════════════════════════════════════════════════════
DEMO_ROWS = (
    [("yaar yeh movie bahut zabardast thi loved it","Positive"),
     ("achha performance diya hero ne bilkul kamaal","Positive"),
     ("mast story thi ending bhi badhiya tha","Positive"),
     ("shandar direction amazing acting great","Positive"),
     ("bohot achhi movie thi sahi mein worth watching","Positive"),
     ("ekdum fantastic bilkul loved every scene","Positive"),
     ("bahut hi badhiya concept loved it yaar","Positive"),
     ("superb performance all actors loved it","Positive"),
     ("bekar film tha paise waste ho gaye bakwas","Negative"),
     ("wahiyat movie skip karo bhai waste of time","Negative"),
     ("itna ganda story dekha hi nahi tha","Negative"),
     ("faltu film boring nahi dekhna chahiye","Negative"),
     ("bekaar direction horrible acting worst ever","Negative"),
     ("bakwas timepass movie bura laga dekhke","Negative"),
     ("terrible story ganda screenplay waste of money","Negative"),
     ("nahi pasand aai bilkul boring thi","Negative"),
     ("theek thi movie kuch khaas nahi average","Neutral"),
     ("dekh sakte ho agar kuch nahi karne ko","Neutral"),
     ("na zyada achhi na zyada buri average","Neutral"),
     ("ek baar dekh lo okay hai typical story","Neutral"),
     ("okay type ki film hai expected se thoda better","Neutral"),
     ("thoda boring thoda interesting mixed feelings","Neutral"),
     ("first half achha second half bekar average overall","Neutral"),
     ("dekh sakte ho not bad not great just okay","Neutral")] * 30
)


def load_dataset():
    """Load SemEval-2020 Hinglish dataset. Falls back to demo data if unavailable."""
    if os.path.exists(CFG.DATA_CSV):
        df = pd.read_csv(CFG.DATA_CSV)
        return df, "local_file"
    try:
        from datasets import load_dataset as hf_load
        ds = hf_load("ishank-juneja/SemEval2020-task9-hinglish")
        parts = []
        for split in ["train", "validation", "test"]:
            if split in ds:
                part = ds[split].to_pandas()
                rmap = {}
                for c in part.columns:
                    if c.lower() in ["sentence","text","tweet"]: rmap[c] = "text"
                    if c.lower() in ["sentiment","label"]:        rmap[c] = "label"
                parts.append(part.rename(columns=rmap)[["text","label"]])
        df = pd.concat(parts, ignore_index=True)
        if df["label"].dtype != object:
            df["label"] = df["label"].map({0:"Positive",1:"Negative",2:"Neutral"})
        df.to_csv(CFG.DATA_CSV, index=False)
        return df, "huggingface_semeval2020"
    except Exception:
        df = pd.DataFrame(DEMO_ROWS, columns=["text","label"])
        df.to_csv(CFG.DATA_CSV, index=False)
        return df, "demo_fallback"


class HinglishDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, lex_feats, use_trans=False):
        self.texts = texts; self.labels = labels
        self.tok   = tokenizer; self.lex = lex_feats; self.trans = use_trans

    def __len__(self): return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        if self.trans:
            text, _ = transliterate_normalize(text)
        enc = self.tok(text, max_length=CFG.MAX_LEN, padding="max_length",
                       truncation=True, return_tensors="pt")
        return {
            "input_ids":      enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "lex_feats":      torch.tensor(self.lex[idx], dtype=torch.float),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ══════════════════════════════════════════════════════════════════════════════
#  TRAINING ENGINE
# ══════════════════════════════════════════════════════════════════════════════
def _one_epoch(model, loader, criterion, opt, sched, is_hybrid):
    model.train(); total = 0
    for b in loader:
        opt.zero_grad()
        ids  = b["input_ids"].to(CFG.DEVICE)
        mask = b["attention_mask"].to(CFG.DEVICE)
        lx   = b["lex_feats"].to(CFG.DEVICE)
        y    = b["label"].to(CFG.DEVICE)
        out  = model(ids, mask, lx) if is_hybrid else model(ids, mask)
        loss = criterion(out, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        total += loss.item()
    return total / len(loader)


def _evaluate(model, loader, criterion, is_hybrid):
    model.eval()
    preds, truth, tloss = [], [], 0
    with torch.no_grad():
        for b in loader:
            ids  = b["input_ids"].to(CFG.DEVICE)
            mask = b["attention_mask"].to(CFG.DEVICE)
            lx   = b["lex_feats"].to(CFG.DEVICE)
            y    = b["label"].to(CFG.DEVICE)
            out  = model(ids, mask, lx) if is_hybrid else model(ids, mask)
            tloss += criterion(out, y).item()
            preds.extend(torch.argmax(out, 1).cpu().numpy())
            truth.extend(y.cpu().numpy())
    return (tloss / len(loader),
            f1_score(truth, preds, average="weighted", zero_division=0),
            accuracy_score(truth, preds),
            preds, truth)


def run_training(epochs, cb=None):
    """
    Train SVM baseline + Vanilla mBERT + Hybrid HinSentX on the SAME data split.
    Saves both models + metrics.json to disk.
    cb(message, pct_0_to_1) — optional Streamlit progress callback.
    """
    def tick(msg, pct):
        if cb: cb(msg, pct)

    # ── Load & prepare data ──────────────────────────────────────────────────
    tick("Loading dataset …", 0.02)
    df, source = load_dataset()
    df["label_id"] = df["label"].map(CFG.LABEL_MAP)
    df.dropna(subset=["label_id"], inplace=True)
    df["clean"] = df["text"].apply(clean_text)
    lex_all = np.stack(df["clean"].apply(get_lex_features).values)

    tick("Splitting data …", 0.05)
    X_tr, X_tmp, y_tr, y_tmp, lx_tr, lx_tmp = train_test_split(
        df["clean"].values, df["label_id"].values.astype(int), lex_all,
        test_size=0.2, random_state=CFG.SEED, stratify=df["label_id"].values)
    X_val, X_te, y_val, y_te, lx_val, lx_te = train_test_split(
        X_tmp, y_tmp, lx_tmp, test_size=0.5, random_state=CFG.SEED, stratify=y_tmp)

    # ── SVM baseline ─────────────────────────────────────────────────────────
    tick("Training SVM + TF-IDF baseline …", 0.07)
    pipe = Pipeline([("tf", TfidfVectorizer(ngram_range=(1,2), max_features=20000)),
                     ("sv", LinearSVC(max_iter=2000))])
    pipe.fit(X_tr, y_tr)
    svm_pred = pipe.predict(X_te)
    svm_acc  = accuracy_score(y_te, svm_pred)
    svm_f1   = f1_score(y_te, svm_pred, average="weighted", zero_division=0)

    # ── Tokenizer ────────────────────────────────────────────────────────────
    tick("Loading mBERT tokenizer (first run downloads ~700 MB) …", 0.10)
    tok = BertTokenizer.from_pretrained(CFG.BASE_MODEL)

    def make_loaders(use_trans):
        kw = dict(batch_size=CFG.BATCH_SIZE, num_workers=0)
        return (DataLoader(HinglishDataset(X_tr,  y_tr,  tok, lx_tr,  use_trans), shuffle=True, **kw),
                DataLoader(HinglishDataset(X_val, y_val, tok, lx_val, use_trans), **kw),
                DataLoader(HinglishDataset(X_te,  y_te,  tok, lx_te,  use_trans), **kw))

    criterion   = nn.CrossEntropyLoss()
    total_steps = len(make_loaders(False)[0]) * epochs
    metrics     = {
        "svm":    {"acc": round(svm_acc,4), "f1": round(svm_f1,4)},
        "mbert":  {"train_loss":[], "val_loss":[], "val_f1":[], "val_acc":[]},
        "hybrid": {"train_loss":[], "val_loss":[], "val_f1":[], "val_acc":[]},
        "dataset": {"source": source, "n_total": len(df),
                    "n_train": len(X_tr), "n_val": len(X_val), "n_test": len(X_te)},
        "trained_epochs": epochs,
        "device": CFG.DEVICE,
        "base_model": CFG.BASE_MODEL,
    }

    # ── Vanilla mBERT ─────────────────────────────────────────────────────────
    tick("Initialising Vanilla mBERT …", 0.12)
    mmodel = VanillaMBERT().to(CFG.DEVICE)
    tr_l, va_l, te_l = make_loaders(False)
    opt_m = AdamW(mmodel.parameters(), lr=CFG.LR, weight_decay=0.01)
    sch_m = get_linear_schedule_with_warmup(opt_m, int(0.1*total_steps), total_steps)
    best_f1_m = 0
    for ep in range(epochs):
        pct = 0.12 + (ep / epochs) * 0.36
        tick(f"mBERT  Epoch {ep+1}/{epochs} …", pct)
        tl = _one_epoch(mmodel, tr_l, criterion, opt_m, sch_m, False)
        vl, vf, va, _, _ = _evaluate(mmodel, va_l, criterion, False)
        metrics["mbert"]["train_loss"].append(round(tl,4))
        metrics["mbert"]["val_loss"].append(round(vl,4))
        metrics["mbert"]["val_f1"].append(round(vf,4))
        metrics["mbert"]["val_acc"].append(round(va,4))
        if vf > best_f1_m:
            best_f1_m = vf
            torch.save(mmodel.state_dict(), CFG.MBERT_PT)

    mmodel.load_state_dict(torch.load(CFG.MBERT_PT, map_location=CFG.DEVICE))
    _, tf1m, tacm, pm, tm = _evaluate(mmodel, te_l, criterion, False)
    metrics["mbert"]["test_f1"]   = round(tf1m,4)
    metrics["mbert"]["test_acc"]  = round(tacm,4)
    metrics["mbert"]["confusion"] = confusion_matrix(tm, pm).tolist()
    metrics["mbert"]["report"]    = classification_report(
        tm, pm, target_names=["Positive","Negative","Neutral"], output_dict=True)

    # ── Hybrid HinSentX ───────────────────────────────────────────────────────
    tick("Initialising Hybrid HinSentX …", 0.50)
    hmodel = HybridHinSentX().to(CFG.DEVICE)
    tr_lh, va_lh, te_lh = make_loaders(True)
    opt_h = AdamW(hmodel.parameters(), lr=CFG.LR, weight_decay=0.01)
    sch_h = get_linear_schedule_with_warmup(opt_h, int(0.1*total_steps), total_steps)
    best_f1_h = 0
    for ep in range(epochs):
        pct = 0.50 + (ep / epochs) * 0.42
        tick(f"Hybrid Epoch {ep+1}/{epochs} …", pct)
        tl = _one_epoch(hmodel, tr_lh, criterion, opt_h, sch_h, True)
        vl, vf, va, _, _ = _evaluate(hmodel, va_lh, criterion, True)
        metrics["hybrid"]["train_loss"].append(round(tl,4))
        metrics["hybrid"]["val_loss"].append(round(vl,4))
        metrics["hybrid"]["val_f1"].append(round(vf,4))
        metrics["hybrid"]["val_acc"].append(round(va,4))
        if vf > best_f1_h:
            best_f1_h = vf
            torch.save(hmodel.state_dict(), CFG.HYBRID_PT)

    hmodel.load_state_dict(torch.load(CFG.HYBRID_PT, map_location=CFG.DEVICE))
    _, tf1h, tach, ph, th = _evaluate(hmodel, te_lh, criterion, True)
    metrics["hybrid"]["test_f1"]   = round(tf1h,4)
    metrics["hybrid"]["test_acc"]  = round(tach,4)
    metrics["hybrid"]["confusion"] = confusion_matrix(th, ph).tolist()
    metrics["hybrid"]["report"]    = classification_report(
        th, ph, target_names=["Positive","Negative","Neutral"], output_dict=True)

    metrics["improvement"] = {
        "acc_delta": round(tach - tacm, 4),
        "f1_delta":  round(tf1h - tf1m, 4),
    }

    tick("Saving metrics …", 0.98)
    with open(CFG.METRICS_JSON, "w") as f:
        json.dump(metrics, f, indent=2)
    tick("Done!", 1.0)
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
#  INFERENCE
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="Loading tokenizer …")
def _get_tokenizer():
    return BertTokenizer.from_pretrained(CFG.BASE_MODEL)


@st.cache_resource(show_spinner="Loading trained models …")
def _load_models():
    tok  = _get_tokenizer()
    m1   = VanillaMBERT().to(CFG.DEVICE)
    m1.load_state_dict(torch.load(CFG.MBERT_PT,  map_location=CFG.DEVICE))
    m1.eval()
    m2   = HybridHinSentX().to(CFG.DEVICE)
    m2.load_state_dict(torch.load(CFG.HYBRID_PT, map_location=CFG.DEVICE))
    m2.eval()
    return tok, m1, m2


def infer(text, tok, model, is_hybrid):
    """Return (label, confidence, scores_dict)."""
    proc = transliterate_normalize(text)[0] if is_hybrid else clean_text(text)
    lx   = get_lex_features(proc)
    enc  = tok(proc, max_length=CFG.MAX_LEN, padding="max_length",
               truncation=True, return_tensors="pt")
    ids  = enc["input_ids"].to(CFG.DEVICE)
    mask = enc["attention_mask"].to(CFG.DEVICE)
    lxt  = torch.tensor(lx).unsqueeze(0).to(CFG.DEVICE)
    with torch.no_grad():
        out   = model(ids, mask, lxt) if is_hybrid else model(ids, mask)
        probs = torch.softmax(out, dim=1).squeeze().cpu().numpy()
    idx = int(np.argmax(probs))
    return CFG.ID2LABEL[idx], float(probs[idx]), {CFG.ID2LABEL[i]: float(p) for i,p in enumerate(probs)}


def lexicon_infer(text):
    """Rule-based demo prediction when model weights don't exist yet."""
    lx = get_lex_features(clean_text(text))
    c  = float(lx[2])
    if c > 0.15:
        label, conf = "Positive", min(0.65 + c * 0.2, 0.88)
    elif c < -0.15:
        label, conf = "Negative", min(0.65 + abs(c) * 0.2, 0.88)
    else:
        label, conf = "Neutral",  0.60
    base   = (1 - conf) / 2
    scores = {l: base for l in CFG.ID2LABEL.values()}
    scores[label] = conf
    return label, conf, scores


# ══════════════════════════════════════════════════════════════════════════════
#  CHARTS
# ══════════════════════════════════════════════════════════════════════════════
BG = "#f8f9ff"

def _fig():
    f = plt.figure()
    f.patch.set_facecolor(BG)
    return f


def chart_bar_comparison(M):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor=BG)
    names  = ["SVM\n(TF-IDF)", "Vanilla\nmBERT", "Hybrid\nHinSentX"]
    colors = ["#94a3b8", "#60a5fa", "#818cf8"]
    kw     = dict(width=0.5, edgecolor="white", linewidth=1.5)
    for ax, vals, title in [
            (axes[0], [M["svm"]["acc"], M["mbert"]["test_acc"], M["hybrid"]["test_acc"]], "Accuracy"),
            (axes[1], [M["svm"]["f1"],  M["mbert"]["test_f1"],  M["hybrid"]["test_f1"]],  "Weighted F1")]:
        bars = ax.bar(names, vals, color=colors, **kw)
        ax.set_ylim(0, 1.15); ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
        ax.set_facecolor(BG); ax.spines[["top","right"]].set_visible(False)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4); ax.set_axisbelow(True)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, v+0.02, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
        d = vals[2]-vals[1]
        ax.annotate("", xy=(2, vals[2]), xytext=(1, vals[1]),
                    arrowprops=dict(arrowstyle="->", color="#6366f1", lw=1.5))
        ax.text(1.5, (vals[1]+vals[2])/2+0.03, f"+{d:.3f}",
                ha="center", color="#6366f1", fontsize=9, fontweight="bold")
    plt.tight_layout(); return fig


def chart_curves(M):
    ep = range(1, len(M["mbert"]["val_f1"])+1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor=BG)
    for ax, key, title in [(axes[0],"val_loss","Validation Loss"),
                           (axes[1],"val_f1",  "Validation F1")]:
        ax.plot(ep, M["mbert"][key],  "o-", c="#60a5fa", lw=2, ms=6, label="Vanilla mBERT")
        ax.plot(ep, M["hybrid"][key], "s-", c="#818cf8", lw=2, ms=6, label="Hybrid HinSentX")
        ax.set_title(title, fontsize=13, fontweight="bold"); ax.set_xlabel("Epoch")
        ax.legend(); ax.set_facecolor(BG)
        ax.spines[["top","right"]].set_visible(False)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4); ax.set_axisbelow(True)
    plt.tight_layout(); return fig


def chart_confmat(M, key, title):
    cm  = np.array(M[key]["confusion"])
    fig, ax = plt.subplots(figsize=(4.5, 4), facecolor=BG)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False,
                xticklabels=["Pos","Neg","Neu"], yticklabels=["Pos","Neg","Neu"],
                linewidths=0.5)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.tight_layout(); return fig


def chart_classf1(M):
    classes = ["Positive","Negative","Neutral"]
    mf1 = [M["mbert"]["report"][c]["f1-score"]  for c in classes]
    hf1 = [M["hybrid"]["report"][c]["f1-score"] for c in classes]
    x   = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(7, 4), facecolor=BG)
    ax.bar(x-.2, mf1, 0.38, label="Vanilla mBERT",  color="#60a5fa", edgecolor="white")
    ax.bar(x+.2, hf1, 0.38, label="Hybrid HinSentX", color="#818cf8", edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(classes); ax.set_ylim(0,1.15)
    ax.set_title("Per-Class F1 Score", fontsize=13, fontweight="bold")
    ax.legend(); ax.spines[["top","right"]].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4); ax.set_axisbelow(True)
    ax.set_facecolor(BG)
    for bar in ax.patches:
        h = bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2, h+0.01, f"{h:.2f}",
                ha="center", va="bottom", fontsize=9)
    plt.tight_layout(); return fig


def chart_dist(df):
    counts = df["label"].value_counts()
    fig, ax = plt.subplots(figsize=(5, 4), facecolor=BG)
    wedges, texts, autos = ax.pie(
        counts.values, labels=counts.index, autopct="%1.1f%%",
        colors=["#4ade80","#f87171","#facc15"],
        startangle=90, pctdistance=0.78,
        wedgeprops=dict(edgecolor="white", linewidth=2))
    for t in texts: t.set_fontsize(12); t.set_fontweight("bold")
    ax.set_title("Label Distribution", fontsize=12, fontweight="bold")
    plt.tight_layout(); return fig


# ══════════════════════════════════════════════════════════════════════════════
#  PREDICTION CARD (UI component)
# ══════════════════════════════════════════════════════════════════════════════
def pred_card(title, label, conf, scores, is_hybrid, changes=None):
    emoji  = {"Positive":"😊","Negative":"😞","Neutral":"😐"}
    color  = {"Positive":"#16a34a","Negative":"#dc2626","Neutral":"#ca8a04"}
    st.markdown(f"**{title}**")
    c1, c2 = st.columns([3,2])
    with c1:
        st.markdown(
            f"<div style='font-size:1.9rem;font-weight:700;color:{color[label]};'>"
            f"{emoji[label]} {label}</div>",
            unsafe_allow_html=True)
        st.caption(f"Confidence: {conf*100:.1f}%")
        st.progress(float(conf))
        for lbl, sc in scores.items():
            bar_w   = int(sc * 100)
            bar_col = color[lbl]
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:8px;font-size:.8rem;"
                f"margin-bottom:3px;'>"
                f"<span style='min-width:72px;'>{lbl}</span>"
                f"<div style='flex:1;background:#e2e8f0;border-radius:4px;height:8px;'>"
                f"<div style='width:{bar_w}%;background:{bar_col};"
                f"border-radius:4px;height:8px;'></div></div>"
                f"<span style='min-width:38px;text-align:right;'>{sc*100:.1f}%</span>"
                f"</div>",
                unsafe_allow_html=True)
    with c2:
        if is_hybrid:
            if changes:
                st.markdown("**Normalizations:**")
                for orig, norm in changes.items():
                    st.markdown(
                        f"<span class='trans-chip'>{orig}</span>"
                        f"<span class='trans-arrow'>→</span>"
                        f"<span class='trans-chip' style='background:#d1fae5;"
                        f"color:#065f46;'>{norm}</span>",
                        unsafe_allow_html=True)
            else:
                st.caption("✓ No spelling variants found")
            lex = get_lex_features(transliterate_normalize(
                      list(scores.keys())[0] if scores else "")[0])
        else:
            st.caption("No transliteration (raw mBERT input)")


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
def render_sidebar():
    trained = os.path.exists(CFG.MBERT_PT) and os.path.exists(CFG.HYBRID_PT)
    with st.sidebar:
        st.markdown("## 🔮 HinSentX")
        st.caption("Hinglish Code-Mixed Sentiment\nM.Tech AI · Jain University · 2026")
        st.divider()
        if trained:
            st.markdown("**Status:** <span class='status-ok'>✓ Models trained</span>",
                        unsafe_allow_html=True)
        else:
            st.markdown("**Status:** <span class='status-no'>✗ Not trained yet</span>",
                        unsafe_allow_html=True)
            st.caption("→ Go to **Train Models** tab")
        if os.path.exists(CFG.METRICS_JSON):
            with open(CFG.METRICS_JSON) as f:
                m = json.load(f)
            st.divider()
            st.markdown("**Last Training**")
            ds = m.get("dataset",{})
            st.markdown(f"- Dataset: `{ds.get('source','?')}`")
            st.markdown(f"- Samples: `{ds.get('n_total','?'):,}`")
            st.markdown(f"- Epochs: `{m.get('trained_epochs','?')}`")
            st.markdown(f"- Device: `{m.get('device','cpu')}`")
            st.markdown(f"- mBERT Acc: `{m.get('mbert',{}).get('test_acc','?')}`")
            st.markdown(f"- Hybrid Acc: `{m.get('hybrid',{}).get('test_acc','?')}`")
            delta = m.get("improvement",{}).get("acc_delta",0)
            if delta:
                st.markdown(f"- Improvement: `+{delta:.4f}`")
        st.divider()
        st.markdown(f"**GPU:** `{'✓ Available' if torch.cuda.is_available() else '✗ CPU mode'}`")
        st.markdown(f"**Base model:** `{CFG.BASE_MODEL}`")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN APP
# ══════════════════════════════════════════════════════════════════════════════
def main():
    render_sidebar()

    st.markdown('<div class="big-title">HinSentX</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">'
        'Hinglish Code-Mixed Sentiment Analysis &nbsp;·&nbsp; '
        'Vanilla mBERT &nbsp;vs&nbsp; Hybrid (mBERT + Transliteration + Lexicon)'
        '</div>', unsafe_allow_html=True)

    TRAINED = os.path.exists(CFG.MBERT_PT) and os.path.exists(CFG.HYBRID_PT)
    METRICS = None
    if os.path.exists(CFG.METRICS_JSON):
        with open(CFG.METRICS_JSON) as f:
            METRICS = json.load(f)

    tab_demo, tab_train, tab_res, tab_val, tab_data, tab_how = st.tabs([
        "🔮 Live Demo", "🚀 Train Models", "📊 Results & Graphs",
        "🧪 Validate", "📂 Dataset Info", "ℹ️ How It Works"])

    # ══════════════════════════════════════════════════════════
    #  TAB 1 — LIVE DEMO
    # ══════════════════════════════════════════════════════════
    with tab_demo:
        st.subheader("Compare: Vanilla mBERT vs Hybrid — side by side")
        if not TRAINED:
            st.warning(
                "⚠️ Models not yet trained — showing **lexicon-only demo mode**. "
                "Go to **Train Models** tab to train both models for real predictions.")

        EXAMPLES = [
            "Yaar yeh movie bahut zabardast thi loved it!",
            "Bekar film tha bakwas story waste of time bro",
            "Theek thi movie average na achhi na buri",
            "Ekdum shandar performance all actors kamaal the",
            "Bohot ganda experience nahi aana chahiye tha",
            "Accha laga mujhe movie bohot badhiaa thi",
        ]
        pick = st.selectbox("Try an example:", ["(enter your own)"] + EXAMPLES)
        text_in = st.text_area(
            "Hinglish text:",
            value="" if pick == "(enter your own)" else pick,
            height=90,
            placeholder="e.g.  Yaar yeh movie bahut zabardast thi, loved it!")

        if st.button("🔮  Analyze Sentiment", type="primary"):
            if not text_in.strip():
                st.warning("Please enter some text first.")
            else:
                norm_text, changes = transliterate_normalize(text_in)
                if TRAINED:
                    tok, mm, hm = _load_models()
                    m_label, m_conf, m_scores = infer(text_in, tok, mm, False)
                    h_label, h_conf, h_scores = infer(text_in, tok, hm, True)
                else:
                    m_label, m_conf, m_scores = lexicon_infer(text_in)
                    h_label, h_conf, h_scores = lexicon_infer(norm_text)

                st.markdown("---")
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown('<div class="model-box">', unsafe_allow_html=True)
                    pred_card("Vanilla mBERT", m_label, m_conf, m_scores, False)
                    st.markdown("</div>", unsafe_allow_html=True)
                with col2:
                    st.markdown('<div class="model-box">', unsafe_allow_html=True)
                    pred_card("Hybrid HinSentX", h_label, h_conf, h_scores, True, changes)
                    st.markdown("</div>", unsafe_allow_html=True)

                st.markdown("---")
                st.markdown("**Preprocessing comparison:**")
                ca, cb_ = st.columns(2)
                with ca:
                    st.caption("mBERT sees (raw cleaned text):")
                    st.code(clean_text(text_in), language=None)
                with cb_:
                    st.caption("Hybrid sees (after transliteration normalization):")
                    st.code(norm_text, language=None)
                lex = get_lex_features(norm_text)
                st.caption(
                    f"Lexicon features → pos: `{lex[0]:.3f}`  "
                    f"neg: `{lex[1]:.3f}`  compound: `{lex[2]:.3f}`")

    # ══════════════════════════════════════════════════════════
    #  TAB 2 — TRAIN MODELS
    # ══════════════════════════════════════════════════════════
    with tab_train:
        st.subheader("Train Both Models")

        if TRAINED:
            st.success(
                "✅ Models are already trained and saved on disk. "
                "They will load automatically every time the app starts — **no retraining needed**. "
                "Click below only if you want to retrain with new settings.")
            if METRICS:
                ds = METRICS.get("dataset",{})
                c1,c2,c3,c4 = st.columns(4)
                c1.metric("Total samples", f"{ds.get('n_total',0):,}")
                c2.metric("Train samples",  f"{ds.get('n_train',0):,}")
                c3.metric("Epochs",         METRICS.get("trained_epochs","?"))
                c4.metric("Device used",    METRICS.get("device","cpu"))

        with st.expander("What happens when you click Train?", expanded=not TRAINED):
            st.markdown("""
1. **Downloads** SemEval-2020 Hinglish dataset (~14k tweets) from HuggingFace automatically
2. **Splits** into train / val / test — same split for both models (fair comparison)
3. **Trains SVM + TF-IDF baseline** — quick benchmark
4. **Trains Vanilla mBERT** — plain fine-tune, no transliteration, no lexicon
5. **Trains Hybrid HinSentX** — mBERT + transliteration normalization + Hindi lexicon
6. **Evaluates** both on identical held-out test set
7. **Saves** `models/mbert_model.pt` and `models/hybrid_model.pt` to disk
8. Next time the app starts, models are loaded instantly — **no retraining**
            """)

        col_a, col_b = st.columns(2)
        epochs = col_a.slider("Epochs", 1, 5, 3,
                              help="1 epoch ≈ 5-10 min CPU. 3 epochs recommended for best results.")
        col_b.info(
            f"⏱ Estimated: `{'~15-25 min (CPU)' if not torch.cuda.is_available() else '~5-8 min (GPU)'}`\n\n"
            f"GPU available: `{'Yes ✓' if torch.cuda.is_available() else 'No — CPU mode'}`")

        if st.button("🚀  Start Training", type="primary"):
            prog   = st.progress(0, text="Initializing …")
            log_ph = st.empty()
            logs   = []

            def cb(msg, pct):
                prog.progress(float(pct), text=msg)
                logs.append(f"[{time.strftime('%H:%M:%S')}]  {msg}")
                log_ph.code("\n".join(logs[-15:]), language=None)

            try:
                res = run_training(epochs, cb)
                prog.progress(1.0, text="✅ Training complete!")
                st.success(
                    f"**Training complete!**\n\n"
                    f"Vanilla mBERT — Accuracy `{res['mbert']['test_acc']:.3f}` | "
                    f"F1 `{res['mbert']['test_f1']:.3f}`\n\n"
                    f"Hybrid HinSentX — Accuracy `{res['hybrid']['test_acc']:.3f}` | "
                    f"F1 `{res['hybrid']['test_f1']:.3f}`\n\n"
                    f"Improvement → +`{res['improvement']['acc_delta']:.3f}` accuracy, "
                    f"+`{res['improvement']['f1_delta']:.3f}` F1")
                st.balloons()
                st.cache_resource.clear()
                st.rerun()
            except Exception as ex:
                st.error(f"Training failed: {ex}")

    # ══════════════════════════════════════════════════════════
    #  TAB 3 — RESULTS & GRAPHS
    # ══════════════════════════════════════════════════════════
    with tab_res:
        st.subheader("Results & Analysis")
        if not METRICS:
            st.info("No results yet — train the models first (Tab 2).")
        else:
            m_acc   = METRICS["mbert"]["test_acc"]
            h_acc   = METRICS["hybrid"]["test_acc"]
            m_f1    = METRICS["mbert"]["test_f1"]
            h_f1    = METRICS["hybrid"]["test_f1"]
            d_acc   = METRICS["improvement"]["acc_delta"]
            d_f1    = METRICS["improvement"]["f1_delta"]

            st.markdown("#### Test-set headline metrics")
            c1,c2,c3,c4,c5 = st.columns(5)
            c1.metric("SVM Acc",     f"{METRICS['svm']['acc']:.3f}", help="TF-IDF + LinearSVC baseline")
            c2.metric("mBERT Acc",   f"{m_acc:.3f}")
            c3.metric("Hybrid Acc",  f"{h_acc:.3f}", f"+{d_acc:.3f} vs mBERT")
            c4.metric("mBERT F1",    f"{m_f1:.3f}")
            c5.metric("Hybrid F1",   f"{h_f1:.3f}",  f"+{d_f1:.3f} vs mBERT")

            st.markdown("---")
            st.markdown("#### Accuracy & Weighted F1 — all three models")
            fig1 = chart_bar_comparison(METRICS)
            st.pyplot(fig1, use_container_width=True)
            plt.close(fig1)

            st.markdown("#### Training curves (val loss + val F1 per epoch)")
            if METRICS["mbert"]["val_f1"]:
                fig2 = chart_curves(METRICS)
                st.pyplot(fig2, use_container_width=True)
                plt.close(fig2)

            st.markdown("#### Per-class F1 comparison")
            fig5 = chart_classf1(METRICS)
            st.pyplot(fig5, use_container_width=True)
            plt.close(fig5)

            st.markdown("#### Confusion matrices")
            cc1, cc2 = st.columns(2)
            with cc1:
                f3 = chart_confmat(METRICS, "mbert",  "Vanilla mBERT")
                st.pyplot(f3, use_container_width=True)
                plt.close(f3)
            with cc2:
                f4 = chart_confmat(METRICS, "hybrid", "Hybrid HinSentX")
                st.pyplot(f4, use_container_width=True)
                plt.close(f4)

            st.markdown("#### Full classification reports")
            rt1, rt2 = st.tabs(["Vanilla mBERT report", "Hybrid HinSentX report"])
            for tab, key in [(rt1,"mbert"), (rt2,"hybrid")]:
                with tab:
                    rpt = METRICS[key]["report"]
                    rows = []
                    for cls in ["Positive","Negative","Neutral","macro avg","weighted avg"]:
                        if cls in rpt:
                            r = rpt[cls]
                            rows.append({
                                "Class":     cls,
                                "Precision": f"{r['precision']:.3f}",
                                "Recall":    f"{r['recall']:.3f}",
                                "F1-Score":  f"{r['f1-score']:.3f}",
                                "Support":   int(r.get("support",0))
                            })
                    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    # ══════════════════════════════════════════════════════════
    #  TAB 4 — VALIDATE
    # ══════════════════════════════════════════════════════════
    with tab_val:
        st.subheader("Validate on New / Custom Data")
        st.markdown(
            "Upload your own CSV with columns `text` + `label` "
            "(labels must be Positive / Negative / Neutral) "
            "to test both models on unseen data. "
            "Great for showing teachers that the model works on real examples.")

        if not TRAINED:
            st.warning("Train the models first (Tab 2) before running validation.")
        else:
            mode = st.radio("Input method:", ["Upload CSV file", "Enter sentences manually"],
                            horizontal=True)
            val_df = None

            if mode == "Upload CSV file":
                up = st.file_uploader("CSV (columns: text, label)", type="csv")
                if up:
                    val_df = pd.read_csv(up)
                    for orig, std in [("Sentence","text"),("Tweet","text"),
                                      ("sentence","text"),("Sentiment","label")]:
                        if orig in val_df.columns:
                            val_df.rename(columns={orig: std}, inplace=True)
                    if "text" not in val_df.columns or "label" not in val_df.columns:
                        st.error("CSV needs 'text' and 'label' columns."); val_df = None
                    else:
                        st.success(f"Loaded {len(val_df)} rows.")
                        st.dataframe(val_df.head(5), use_container_width=True)
            else:
                n = st.number_input("Number of sentences", 2, 20, 5)
                ts, ls = [], []
                for i in range(int(n)):
                    c1_, c2_ = st.columns([3,1])
                    ts.append(c1_.text_input(f"Text {i+1}", key=f"vt{i}"))
                    ls.append(c2_.selectbox("Label", ["Positive","Negative","Neutral"], key=f"vl{i}"))
                if st.button("Use these sentences"):
                    val_df = pd.DataFrame({"text":ts, "label":ls})
                    val_df = val_df[val_df["text"].str.strip() != ""].reset_index(drop=True)

            if val_df is not None and st.button("▶  Run Validation", type="primary"):
                val_df["label_id"] = val_df["label"].map(CFG.LABEL_MAP)
                val_df.dropna(subset=["label_id"], inplace=True)
                val_df["label_id"] = val_df["label_id"].astype(int)
                tok, mm, hm = _load_models()
                mp, hp = [], []
                with st.spinner("Running both models …"):
                    for _, row in val_df.iterrows():
                        ml,_,_ = infer(row["text"], tok, mm, False)
                        hl,_,_ = infer(row["text"], tok, hm, True)
                        mp.append(CFG.LABEL_MAP[ml])
                        hp.append(CFG.LABEL_MAP[hl])
                y = val_df["label_id"].values
                m_a = accuracy_score(y, mp); h_a = accuracy_score(y, hp)
                m_f = f1_score(y, mp, average="weighted", zero_division=0)
                h_f = f1_score(y, hp, average="weighted", zero_division=0)
                c1,c2,c3,c4 = st.columns(4)
                c1.metric("mBERT Accuracy",  f"{m_a:.3f}")
                c2.metric("Hybrid Accuracy", f"{h_a:.3f}", f"{h_a-m_a:+.3f}")
                c3.metric("mBERT F1",        f"{m_f:.3f}")
                c4.metric("Hybrid F1",       f"{h_f:.3f}", f"{h_f-m_f:+.3f}")
                val_df["mBERT Pred"]  = [CFG.ID2LABEL[p] for p in mp]
                val_df["Hybrid Pred"] = [CFG.ID2LABEL[p] for p in hp]
                val_df["mBERT ✓"]    = (y == np.array(mp))
                val_df["Hybrid ✓"]   = (y == np.array(hp))
                st.dataframe(
                    val_df[["text","label","mBERT Pred","Hybrid Pred","mBERT ✓","Hybrid ✓"]],
                    use_container_width=True, hide_index=True)

    # ══════════════════════════════════════════════════════════
    #  TAB 5 — DATASET INFO
    # ══════════════════════════════════════════════════════════
    with tab_data:
        st.subheader("Dataset Details")
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown("""
#### SemEval-2020 Task 9 — Hinglish Sentiment
| Field | Detail |
|---|---|
| **Full name** | Sentiment Analysis for Code-Mixed Social Media Text |
| **Language** | Hinglish (Hindi + English, Romanized) |
| **Source** | Twitter — Indian social media |
| **Total size** | ~14,000 labeled tweets |
| **Split** | Train ~11,335 · Val ~1,260 · Test ~1,500 |
| **Classes** | Positive · Negative · Neutral |
| **HuggingFace** | `ishank-juneja/SemEval2020-task9-hinglish` |
| **Paper** | Patwa et al. COLING 2020 |
| **arXiv** | https://arxiv.org/abs/2008.09442 |

#### Why This Dataset is Challenging
| Challenge | Example | Why Hard |
|---|---|---|
| Spelling variants | accha / achha / acha | Same word, 3 forms |
| Mixed language | "yaar yeh amazing tha" | Hindi + English in one sentence |
| No standard Romanization | bohot / bhaut / bahut | No official spelling |
| Sarcasm | "kya achha movie tha 🙄" | Positive word, negative meaning |
| Short text | "bakwas" | Single-word review |
            """)
        with col2:
            if os.path.exists(CFG.DATA_CSV):
                df_d = pd.read_csv(CFG.DATA_CSV)
                fig_d = chart_dist(df_d)
                st.pyplot(fig_d, use_container_width=True)
                plt.close(fig_d)
                st.caption(f"Total: {len(df_d):,} samples")
            else:
                st.info("Dataset loads when training starts.")

        if os.path.exists(CFG.DATA_CSV):
            st.markdown("#### Sample Tweets from Dataset")
            df_d = pd.read_csv(CFG.DATA_CSV)
            sample = df_d.groupby("label").head(3)[["text","label"]].reset_index(drop=True)
            st.dataframe(sample, use_container_width=True, hide_index=True)

    # ══════════════════════════════════════════════════════════
    #  TAB 6 — HOW IT WORKS
    # ══════════════════════════════════════════════════════════
    with tab_how:
        st.subheader("How the Hybrid Model Beats Vanilla mBERT")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("""
#### Vanilla mBERT (Baseline)
```
Raw Hinglish input
         │
    clean_text()
         │  Remove URLs, mentions
         │  Lowercase
         │
  mBERT Tokenizer
         │  "accha" → ['ac','##cha']  ⚠
         │  "achha" → ['ach','##ha']  ⚠
         │  Same word, different subwords!
         │
  mBERT Encoder
  (12 transformer layers)
         │
  [CLS] embedding
  (768 dimensions)
         │
  Dropout → Linear(128) → ReLU
         │
  Linear(3) → Softmax
         │
  Positive / Negative / Neutral
```
**Problem:** Spelling variants of the same Hindi word produce different subword tokens → different embeddings → unstable predictions
            """)
        with c2:
            st.markdown("""
#### Hybrid HinSentX (Proposed)
```
Raw Hinglish input
         │
 transliterate_normalize()
         │  accha  → achha  ✓
         │  bohot  → bahut  ✓
         │  bekaar → bekar  ✓
         │  jabardast → zabardast ✓
         │
  mBERT Tokenizer
         │  "achha" → ['ach','##ha'] (consistent!)
         │
  mBERT Encoder
  (12 transformer layers)
         │
  [CLS] embedding (768-dim)
         │
         ├── get_lex_features()
         │     pos_score  = +0.275
         │     neg_score  =  0.000
         │     compound   = +1.000
         │          ↓
  concat([CLS, lex])  → 771-dim
         │
  Dropout → Linear(128) → ReLU
         │
  Linear(3) → Softmax
         │
  Positive / Negative / Neutral
```
**Why better:** Consistent tokenization + explicit Hindi sentiment signal
            """)

        st.markdown("---")
        st.markdown("#### Transliteration Examples — What the Normalizer Does")
        df_ex = pd.DataFrame([
            ("accha laga movie dekh ke",     "achha laga movie dekh ke",    "accha → achha"),
            ("bohat zabardust performance",   "bahut zabardast performance",  "bohat → bahut, zabardust → zabardast"),
            ("bilkull bakwaas film thi",      "bilkul bakwas film thi",       "bilkull → bilkul, bakwaas → bakwas"),
            ("bohot bekaaar direction tha",   "bahut bekar direction tha",    "bohot → bahut, bekaaar → bekar"),
            ("ekdum mast thi acting",         "bilkul mast thi acting",       "ekdum → bilkul (synonym)"),
        ], columns=["Input text", "After normalization", "Changes made"])
        st.dataframe(df_ex, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("#### Lexicon Feature Explanation")
        st.markdown("""
| Feature | Formula | Purpose |
|---|---|---|
| `pos_score` | Σ(positive word scores) / total tokens | Density of positive Hindi words in text |
| `neg_score` | Σ(negative word scores) / total tokens | Density of negative Hindi words in text |
| `compound` | (pos − neg) / (pos + neg) | Overall polarity direction (−1 to +1) |

These 3 numbers are **appended** to mBERT's 768-dimensional CLS embedding before classification.
mBERT alone might give low confidence on rare Hinglish words — the lexicon provides an explicit signal.
        """)

        st.markdown("---")
        st.markdown("#### References")
        st.markdown("""
1. Patwa et al. (2020) — *SemEval-2020 Task 9: Sentiment Analysis for Code-Mixed Social Media Text* — [arxiv.org/abs/2008.09442](https://arxiv.org/abs/2008.09442)
2. Devlin et al. (2019) — *BERT: Pre-training of Deep Bidirectional Transformers* — [arxiv.org/abs/1810.04805](https://arxiv.org/abs/1810.04805)
3. Khanuja et al. (2020) — *GLUECoS: Evaluation Benchmark for Code-Switched NLP* — [arxiv.org/abs/2004.12376](https://arxiv.org/abs/2004.12376)
---
*Vicky Kumar · M.Tech AI Sem II · Jain (Deemed-to-be) University, Bengaluru · Guide: Dr. Jayashri Inchal · 2026*
        """)


if __name__ == "__main__":
    main()
