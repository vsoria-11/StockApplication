# [AI-GENERATED]
"""Headline sentiment with FinBERT, a language model trained on financial text.

This uses a compressed copy of FinBERT (about 110 MB instead of 440 MB) that runs without PyTorch,
so it loads faster and fits in free hosting. If it cannot load, a simple word-list scorer (VADER)
takes over and the page says so. News is context only: it never changes a rating."""
import json

import numpy as np
import streamlit as st

MODEL = "Xenova/finbert"          # compressed copy of ProsusAI/finbert
MIN_HEADLINES = 3


@st.cache_resource(show_spinner=False)
def load_finbert():
    """Download once, then keep in memory for everyone."""
    import onnxruntime
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json"))
    tokenizer.enable_truncation(128)
    tokenizer.enable_padding()
    session = onnxruntime.InferenceSession(hf_hub_download(MODEL, "onnx/model_quantized.onnx"),
                                           providers=["CPUExecutionProvider"])
    with open(hf_hub_download(MODEL, "config.json"), encoding="utf-8") as f:
        labels = [name.lower() for _, name in sorted(json.load(f)["id2label"].items(), key=lambda kv: int(kv[0]))]
    return tokenizer, session, labels


def finbert_scores(titles, tokenizer, session, labels):
    """Chance of positive minus chance of negative, from -1 to +1."""
    encoded = tokenizer.encode_batch(list(titles))
    values = {"input_ids": [e.ids for e in encoded], "attention_mask": [e.attention_mask for e in encoded],
              "token_type_ids": [e.type_ids for e in encoded]}
    wanted = {i.name for i in session.get_inputs()}
    logits = session.run(None, {k: np.array(v, dtype=np.int64) for k, v in values.items() if k in wanted})[0]
    odds = np.exp(logits - logits.max(axis=1, keepdims=True))
    odds = odds / odds.sum(axis=1, keepdims=True)
    return (odds[:, labels.index("positive")] - odds[:, labels.index("negative")]).tolist()


@st.cache_data(ttl=900, show_spinner=False)
def score(titles):
    """Returns (scores, engine name). Remembered for 15 minutes so moving a slider does not rescore the news."""
    try:
        return finbert_scores(titles, *load_finbert()), "FinBERT"
    except Exception:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        vader = SentimentIntensityAnalyzer()
        return [vader.polarity_scores(t)["compound"] for t in titles], "VADER"


def tone(value):
    return "Positive" if value >= 0.15 else "Negative" if value <= -0.15 else "Neutral"
