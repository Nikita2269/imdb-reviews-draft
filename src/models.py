import time
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


def fit_best_logreg(X_tr, y_tr, X_va, y_va, c_list, seed=42):
    best_clf, best_c, best_f1 = None, None, -1.0
    for c in c_list:
        clf = LogisticRegression(C=c, max_iter=1000, random_state=seed)
        clf.fit(X_tr, y_tr)
        f1 = f1_score(y_va, clf.predict(X_va), average="macro")
        if f1 > best_f1:
            best_f1, best_c, best_clf = f1, c, clf
    return best_clf, best_c, best_f1


def fit_best_svc(X_tr, y_tr, X_va, y_va, c_list, seed=42):
    best_clf, best_c, best_f1 = None, None, -1.0
    for c in c_list:
        clf = LinearSVC(C=c, random_state=seed)
        clf.fit(X_tr, y_tr)
        f1 = f1_score(y_va, clf.predict(X_va), average="macro")
        if f1 > best_f1:
            best_f1, best_c, best_clf = f1, c, clf
    return best_clf, best_c, best_f1


def fit_best_nb(X_tr, y_tr, X_va, y_va, alpha_list):
    best_clf, best_a, best_f1 = None, None, -1.0
    for a in alpha_list:
        clf = MultinomialNB(alpha=a)
        clf.fit(X_tr, y_tr)
        f1 = f1_score(y_va, clf.predict(X_va), average="macro")
        if f1 > best_f1:
            best_f1, best_a, best_clf = f1, a, clf
    return best_clf, best_a, best_f1


def fit_rf(X_tr, y_tr, n_estimators=200, max_depth=20, seed=42):
    t0 = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        n_jobs=-1,
        random_state=seed,
    ).fit(X_tr, y_tr)
    return rf, time.perf_counter() - t0


def fit_catboost(X_tr, y_tr, X_va, y_va, iterations=400, depth=6, lr=0.08, seed=42):
    t0 = time.perf_counter()
    cb = CatBoostClassifier(
        iterations=iterations,
        depth=depth,
        learning_rate=lr,
        random_seed=seed,
        verbose=0,
        allow_writing_files=False,
    )
    cb.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=40, verbose=False)
    return cb, time.perf_counter() - t0


def fit_voting(logreg_c, svc_c, nb_alpha, X_tr, y_tr, seed=42):
    t0 = time.perf_counter()
    voter = VotingClassifier(
        estimators=[
            ("logreg", LogisticRegression(C=logreg_c, max_iter=1000, random_state=seed)),
            ("svc", LinearSVC(C=svc_c, random_state=seed)),
            ("nb", MultinomialNB(alpha=nb_alpha)),
        ],
        voting="hard",
    ).fit(X_tr, y_tr)
    return voter, time.perf_counter() - t0
