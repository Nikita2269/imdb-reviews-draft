import re
from html import unescape
from sklearn.model_selection import train_test_split

def clean_text(text):
    text = re.sub(r"<[^>]+>", " ", unescape(text)).lower()
    return re.sub(r"\s+", " ", text).strip()

def prepare_data(df):
    clean = df.dropna(subset=["review", "sentiment"]).copy()
    clean["review"] = clean["review"].map(clean_text)
    clean = clean[clean["review"].ne("") & clean["sentiment"].isin(["positive", "negative"])]
    # Исключаем противоречивые метки и дубликаты до разбиения.
    conflicts = clean.groupby("review")["sentiment"].transform("nunique") > 1
    clean = clean.loc[~conflicts].drop_duplicates(subset="review").reset_index(drop=True)
    X_train, X_rest, y_train, y_rest = train_test_split(clean["review"], clean["sentiment"], test_size=0.2, random_state=42, stratify=clean["sentiment"])
    X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=0.5, random_state=42, stratify=y_rest)
    return X_train, X_val, X_test, y_train, y_val, y_test
