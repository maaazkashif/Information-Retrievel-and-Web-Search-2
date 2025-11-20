# eval.py
# Name - Maaz Kashif

import json
import math
import re
from nltk.stem import PorterStemmer

INDEX_FILE = "inverted_index.json"
DOC_STATS_FILE = "doc_stats.json"
STOP_FILE = "stopwords.txt"
QUERY_FILE = "query.text"
QRELS_FILE = "qrels.text"

def load_stopwords(path):
    with open(path, "r") as f:
        return set(w.strip().lower() for w in f if w.strip())

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def parse_queries(path):
    queries = {}
    current_id, text = None, ""
    with open(path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith(".I"):
                if current_id:
                    queries[current_id] = text.strip()
                current_id = line.split()[1]
                text = ""
            elif line.startswith(".W"):
                continue
            else:
                text += line.strip() + " "
        if current_id:
            queries[current_id] = text.strip()
    return queries

def parse_qrels(path):
    qrels = {}
    with open(path, "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            qid, docid = parts[0], parts[1]
            qrels.setdefault(qid, set()).add(docid.lstrip("0"))
    return qrels

def compute_similarity(query, index, doc_lengths, stopwords):
    ps = PorterStemmer()
    q_tokens = [t for t in tokenize(query) if t not in stopwords]
    q_stems = [ps.stem(t) for t in q_tokens]

    q_tf = {}
    for term in q_stems:
        q_tf[term] = q_tf.get(term, 0) + 1

    N = len(doc_lengths)
    q_weights = {}
    for term, freq in q_tf.items():
        if term in index:
            df = len(index[term])
            idf = math.log10(N / df)
            q_weights[term] = (1 + math.log10(freq)) * idf

    q_norm = math.sqrt(sum(w ** 2 for w in q_weights.values()))
    if q_norm == 0:
        return []

    scores = {}
    for term, q_w in q_weights.items():
        if term not in index:
            continue
        for doc_id, freq in index[term].items():
            df = len(index[term])
            idf = math.log10(N / df)
            d_w = (1 + math.log10(freq)) * idf
            scores[doc_id] = scores.get(doc_id, 0) + (q_w * d_w)

    for doc_id in scores:
        scores[doc_id] /= (q_norm * doc_lengths.get(doc_id, 1e-10))

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in ranked]

def average_precision(retrieved, relevant):
    if not relevant:
        return 0.0
    hits, sum_prec = 0, 0.0
    for i, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            hits += 1
            sum_prec += hits / i
    return sum_prec / len(relevant)

def r_precision(retrieved, relevant):
    R = len(relevant)
    retrieved_R = retrieved[:R]
    hits = len(set(retrieved_R) & relevant)
    return hits / R if R else 0.0

def main():
    stopwords = load_stopwords(STOP_FILE)
    with open(INDEX_FILE, "r") as f:
        index = json.load(f)
    with open(DOC_STATS_FILE, "r") as f:
        doc_lengths = json.load(f)
    queries = parse_queries(QUERY_FILE)
    qrels = parse_qrels(QRELS_FILE)

    aps, rps = [], []
    for qid, query_text in queries.items():
        retrieved = compute_similarity(query_text, index, doc_lengths, stopwords)
        relevant = qrels.get(qid.zfill(2), set())
        ap = average_precision(retrieved, relevant)
        rp = r_precision(retrieved, relevant)
        aps.append(ap)
        rps.append(rp)
        print(f"Query {qid}: AP={ap:.4f}, R-Prec={rp:.4f}")

    print("\nFinal Results:")
    print(f"MAP = {sum(aps)/len(aps):.4f}")
    print(f"Mean R-Precision = {sum(rps)/len(rps):.4f}")

if __name__ == "__main__":
    main()
