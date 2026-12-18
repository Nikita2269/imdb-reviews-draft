import re
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

NEG_WORDS = {"not", "no", "never", "neither", "nobody", "nothing", "nowhere", "hardly"}


def text_stats(texts):
    rows = []
    for text in texts:
        s = str(text)
        words = s.split()
        n_words = len(words)
        n_chars = len(s)
        punct = s.count("!") + s.count("?")
        caps = sum(1 for w in words if len(w) > 1 and w.isupper())
        negs = sum(1 for w in words if re.sub(r"[^a-z]", "", w.lower()) in NEG_WORDS)
        caps_share = caps / n_words if n_words else 0.0
        rows.append([n_words, n_chars, punct, caps_share, negs])
    return np.asarray(rows, dtype=np.float32)


def make_tfidf(max_features=50000, ngram_range=(1, 2), min_df=2, sublinear_tf=True):
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=sublinear_tf,
    )


def make_svd_features(X_tr_tfidf, X_va_tfidf, X_te_tfidf, st_tr, st_va, st_te, n_components=150, seed=42):
    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    tr_svd = svd.fit_transform(X_tr_tfidf)
    va_svd = svd.transform(X_va_tfidf)
    te_svd = svd.transform(X_te_tfidf)

    scaler = StandardScaler()
    tr_st = scaler.fit_transform(st_tr)
    va_st = scaler.transform(st_va)
    te_st = scaler.transform(st_te)

    return (
        np.hstack([tr_svd, tr_st]).astype(np.float32),
        np.hstack([va_svd, va_st]).astype(np.float32),
        np.hstack([te_svd, te_st]).astype(np.float32),
        svd,
    )
