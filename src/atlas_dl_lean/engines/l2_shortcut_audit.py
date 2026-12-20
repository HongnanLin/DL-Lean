"""Label priors, rank-based length effects, out-of-fold lexical probes and split shift.

Only training inputs enter the fitted probe. Answer text is used solely to
summarize the distribution of first words. There is no learned test-set feature.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
import unicodedata

import numpy as np

from ..core.documents import loads
from ..core.integrity import digest, require, typed

DEFAULTS = {"majority": .65, "auc": .65, "surface": .65, "lift": .10, "shift": .20}
SPLITS = ("train", "dev", "test")
NUMERIC = ("characters", "tokens", "duration", "option_position")
VOCAB, MAX_ROWS, MAX_CLASSES = 256, 3000, 32
TOKEN = re.compile(r"[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+", re.UNICODE)


@dataclass(frozen=True)
class _Example:
    key: str
    group: str
    label: str
    words: frozenset
    first: str | None
    numeric: tuple


def _hash(value):
    return hashlib.sha256(str(value).encode()).digest()


def _id(value):
    require(type(value) in (str, int) and str(value).strip(), "invalid label, group or id")
    return str(value)


def _words(text):
    require(isinstance(text, str) and len(text) <= 256000, "invalid text")
    return TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())


def _example(row, group_key):
    require(type(row) is dict, "expected JSON objects")
    key = _id(row["id"])
    group = _id(row[group_key])
    surface = row.get("text", row.get("question", row.get("prompt")))
    tokens = _words(surface) if surface is not None else []
    answer = _words(row["answer"]) if row.get("answer") is not None else []
    duration, position = row.get("duration"), row.get("option_position")
    for v in (duration, position):
        require(v is None or typed(v) and 0 <= v <= 1e15, "invalid duration or position")
    values = ((len(surface), len(tokens)) if surface is not None else (None, None)) + (duration, position)
    return _Example(key, group, _id(row["label"]), frozenset(tokens[:512]), answer[0] if answer else None, values)


def _prior(values):
    hist = Counter(values)
    if not hist:
        return None
    n = sum(hist.values())
    common = max(hist.values())
    probabilities = [v/n for v in sorted(hist.values())]
    return dict(n=n, classes=len(hist), majority=common/n, uniform_ratio=common*len(hist)/n,
                entropy_bits=-math.fsum(p*math.log2(p) for p in probabilities))


def _association(rows, index):
    valid = [(r.numeric[index], r.label) for r in rows if r.numeric[index] is not None]
    if not valid:
        return None
    n = len(valid)
    # Average ranks for ties. One-vs-rest works for categorical, non-numeric labels.
    valid.sort()
    ranks = np.empty(n, dtype=float)
    start = 0
    while start < n:
        stop = start + 1
        while stop < n and valid[stop][0] == valid[start][0]:
            stop += 1
        ranks[start:stop] = (start+1+stop)/2
        start = stop
    classes = Counter(v for _, v in valid)
    x = np.array([v for v, _ in valid], dtype=float)
    x -= x.mean()
    sd = np.sqrt(np.dot(x, x))
    measurements = []
    for category, count in sorted(classes.items(), key=lambda item:(-item[1], item[0]))[:MAX_CLASSES]:
        if count == n:
            continue
        y = np.fromiter((v == category for _, v in valid), bool, count=n)
        auc = float((ranks[y].sum() - count*(count+1)/2) / (count*(n-count)))
        denom = sd * math.sqrt(count*(n-count)/n)
        correlation = float(x[y].sum()/denom) if denom else None
        measurements.append(dict(auc=auc, separability=max(auc, 1-auc), correlation=correlation,
                                 class_index=len(measurements), positives=count))
    worst = max(measurements, key=lambda r:r["separability"], default=None)
    return dict(n=n, missing=len(rows)-n, worst=worst, classes=len(classes), tested=len(measurements),
                class_order="descending prevalence, then lexical", constant=bool(sd == 0))


def _ks(left, right):
    if not left or not right:
        return None
    a, b = Counter(left), Counter(right)
    i = j = 0
    largest = 0.
    for value in sorted(a.keys() | b.keys()):
        i, j = i+a[value], j+b[value]
        largest = max(largest, abs(i/len(left) - j/len(right)))
    return largest


def _drift(a, b):
    counts = [Counter(r.label for r in rows) for rows in (a,b)]
    tv = math.fsum(abs(counts[0][k]/len(a)-counts[1][k]/len(b))
                   for k in sorted(counts[0].keys() | counts[1].keys())) / 2
    shift = {k:_ks(*[[r.numeric[i] for r in rows if r.numeric[i] is not None] for rows in (a,b)])
             for i,k in enumerate(NUMERIC)}
    return dict(label_total_variation=tv, kolmogorov_smirnov=shift)


def _matrices(train, valid):
    freq = Counter(w for row in train for w in row.words)
    vocab = sorted((w for w,n in freq.items() if n >= 2 and n < len(train)),
                   key=lambda w:(-freq[w], w))[:VOCAB]
    mapping = {w:i for i,w in enumerate(vocab)}
    columns = [i for i in range(len(NUMERIC)) if all(r.numeric[i] is not None for r in train)]
    d = len(vocab)+len(columns)+1

    def features(rows):
        matrix = np.zeros((len(rows), d), dtype=float)
        for i, row in enumerate(rows):
            for word in row.words:
                if word in mapping:
                    matrix[i,mapping[word]] = 1.
            matrix[i,len(vocab):-1] = [np.nan if row.numeric[j] is None else row.numeric[j] for j in columns]
        matrix[:,-1] = 1.
        return matrix

    x, z = features(train), features(valid)
    numeric = slice(len(vocab), -1)
    center, spread = x[:,numeric].mean(0), x[:,numeric].std(0)
    for array in (x,z):
        block = array[:,numeric]
        block -= center
        block /= np.where(spread > 1e-12, spread, 1.)
        np.nan_to_num(block, copy=False, nan=0.)
        np.clip(block, -8., 8., out=block)
    return x, z


def _predict(train, valid):
    x, z = _matrices(train, valid)
    counts = Counter(row.label for row in train)
    labels = sorted(counts)
    ids = {key:i for i,key in enumerate(labels)}
    target = np.array([ids[row.label] for row in train])
    weights = np.zeros((x.shape[1],len(labels)))
    # Deterministic full-batch softmax, bounded learning rate and L2 regularization.
    rate = 1. / max(1., float(np.einsum("ij,ij->",x,x)/len(train)))
    for _ in range(50):
        pred = np.einsum("ij,jk->ik",x,weights)
        pred -= pred.max(axis=1,keepdims=True)
        np.exp(pred,out=pred)
        pred /= pred.sum(axis=1,keepdims=True)
        pred[np.arange(len(train)),target] -= 1.
        grad = np.einsum("ij,ik->jk",x,pred) / len(train)
        grad[:-1] += .01*weights[:-1]
        weights -= rate*grad
    output = np.einsum("ij,jk->ik",z,weights).argmax(axis=1)
    mode = max(labels, key=counts.get)
    return sum(int(labels[i] == r.label) for i,r in zip(output,valid)), sum(r.label == mode for r in valid)


def _score(hits, dummy, n):
    return dict(n=n, logistic_accuracy=hits/n, dummy_accuracy=dummy/n, lift=(hits-dummy)/n)


def _probe(splits):
    bounded = {k: sorted(v, key=lambda r:(_hash(r.key), r.key))[:MAX_ROWS] for k,v in splits.items()}
    train = bounded["train"]
    groups = sorted({r.group for r in train}, key=lambda g:(_hash(g),g))
    if len(groups) < 5 or len({r.label for r in train}) > MAX_CLASSES:
        return dict(status="unavailable", reason="need five independent groups and at most 32 classes")
    indices = {g:i%5 for i,g in enumerate(groups)}
    hits = dummy = 0
    for i in range(5):
        left = [r for r in train if indices[r.group] != i]
        right = [r for r in train if indices[r.group] == i]
        h,d = _predict(left,right)
        hits += h
        dummy += d
    scores = {"train_oof":_score(hits,dummy,len(train))}
    for split in ("dev","test"):
        rows = bounded[split]
        scores[split] = _score(*_predict(train,rows),len(rows))
    return dict(status="ok", folds=5, vocabulary_cap=VOCAB, row_cap_per_split=MAX_ROWS, scores=scores,
                capped=any(len(v)>MAX_ROWS for v in splits.values()))


def audit(data, *, policy=None, group_key="id"):
    require(isinstance(data,dict) and set(data) == set(SPLITS), "need train, dev and test")
    require(isinstance(group_key,str) and group_key.strip(), "invalid grouping")
    policy = {} if policy is None else policy
    require(type(policy) is dict and set(policy) <= set(DEFAULTS)
            and all(typed(v) and 0 <= v <= 1 for v in policy.values()), "invalid shortcut policy")
    params = {**DEFAULTS, **policy}
    parts, report, reasons = {}, {}, []
    groups = set()
    for key in SPLITS:
        rows = [_example(r, group_key) for r in data[key]]
        require(rows and len({r.key for r in rows}) == len(rows), "empty split or duplicate id")
        current = {r.group for r in rows}
        require(not groups.intersection(current), "overlapping group ids across splits")
        groups.update(current)
        parts[key] = rows
        prior = _prior(r.label for r in rows)
        first = _prior(r.first for r in rows if r.first is not None)
        associations = {k:_association(rows,i) for i,k in enumerate(NUMERIC)}
        report[key] = dict(label=prior, answer_first_word=first, single_feature=associations)
        if prior["majority"] >= params["majority"]:
            reasons.append(key+".class_prior")
        if first and first["majority"] >= params["majority"]:
            reasons.append(key+".first_word_prior")
        for feature, measurement in associations.items():
            if measurement and measurement["worst"] and measurement["worst"]["separability"] >= params["auc"]:
                reasons.append(key+"."+feature+".auc")
    shift = {k+"_vs_test":_drift(parts[k],parts["test"]) for k in ("train","dev")}
    for key,row in shift.items():
        if max(row["label_total_variation"], *(v or 0. for v in row["kolmogorov_smirnov"].values())) >= params["shift"]:
            reasons.append(key+".distribution")
    probe = _probe(parts)
    for key, score in probe.get("scores",{}).items():
        if score["logistic_accuracy"] >= params["surface"] and score["lift"] >= params["lift"]:
            reasons.append(key+".surface")
    return dict(schema="dl-lean.shortcut@1", status="pass", verified=False, policy=params, group_key=group_key,
                splits=report, shift=shift, probe=probe, alerts=["SHORTCUT_ALERT"] if reasons else [],
                reasons=sorted(reasons), training_scope="train only; five group-disjoint folds and fixed dev/test")


def audit_files(train, dev, test, *, policy=None, group_key="id"):
    paths = dict(zip(SPLITS, map(Path, (train, dev, test))))
    before = {k:digest(p) for k,p in paths.items()}
    data = {}
    for key, path in paths.items():
        with path.open("rb") as f:
            data[key] = [loads(line) for line in f if line.strip()]
    result = audit(data, policy=policy, group_key=group_key)
    require(before == {k:digest(p) for k,p in paths.items()}, "split changed during audit")
    return dict(result, inputs=before)
