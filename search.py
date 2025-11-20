# search.py
# Name - Maaz Kashif

import json
import math
import re
from nltk.stem import PorterStemmer

# file paths
INDEX_FILE = "inverted_index.json"
DOC_STATS_FILE = "doc_stats.json"
STOP_FILE = "stopwords.txt"
CACM_FILE = "cacm.all"
RESULTS_FILE = "results.txt"

def load_stopwords(path):
    with open(path, "r") as f:
        return set(w.strip().lower() for w in f if w.strip())

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def parse_titles_and_authors(path):
    """Load titles and authors for displaying results"""
    data = {}
    current_id, title, author = None, "", ""
    section = None
    with open(path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith(".I"):
                if current_id:
                    data[current_id] = {"title": title.strip(), "author": author.strip()}
                current_id = line.split()[1]
                title, author = "", ""
            elif line.startswith(".T"):
                section = "T"
            elif line.startswith(".A"):
                section = "A"
            elif line.startswith(".W"):
                section = "W"
            elif line.startswith(".X"):
                section = "X"
            else:
                if section == "T":
                    title += line.strip() + " "
                elif section == "A":
                    author += line.strip() + " "
        if current_id:
            data[current_id] = {"title": title.strip(), "author": author.strip()}
    return data

def compute_similarity(query, index, doc_lengths, stopwords, top_k=10):
    ps = PorterStemmer()

    # preprocess query
    q_tokens = [t for t in tokenize(query) if t not in stopwords]
    q_stems = [ps.stem(t) for t in q_tokens]

    # build query term frequencies
    q_tf = {}
    for term in q_stems:
        q_tf[term] = q_tf.get(term, 0) + 1

    # compute query weights tf-idf
    N = len(doc_lengths)
    q_weights = {}
    for term, freq in q_tf.items():
        if term in index:
            df = len(index[term])
            idf = math.log10(N / df)
            q_weights[term] = (1 + math.log10(freq)) * idf

    # normalize query vector
    q_norm = math.sqrt(sum(w ** 2 for w in q_weights.values()))
    if q_norm == 0:
        return []

    # compute cosine similarity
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
    return ranked[:top_k]

def main():
    stopwords = load_stopwords(STOP_FILE)
    with open(INDEX_FILE, "r") as f:
        index = json.load(f)
    with open(DOC_STATS_FILE, "r") as f:
        doc_lengths = json.load(f)
    titles = parse_titles_and_authors(CACM_FILE)

    print("Search system is ready.")
    print("Enter your query to begin (type 'exit' to quit).")

    while True:
        query = input("\nQuery: ").strip()
        if query.lower() in ["exit", "quit"]:
            break
        results = compute_similarity(query, index, doc_lengths, stopwords, top_k=10)
        print("\nTop Results:\n")
        with open(RESULTS_FILE, "a") as out:
            out.write(f"Query: {query}\n")
            for rank, (doc_id, score) in enumerate(results, 1):
                title = titles.get(doc_id, {}).get("title", "(No Title)")
                author = titles.get(doc_id, {}).get("author", "(Unknown Author)")
                print(f"{rank}. [Doc {doc_id}] {title} — {author} (score={score:.4f})")
                out.write(f"{rank}. {doc_id} {score:.4f}\n")
            out.write("\n")

if __name__ == "__main__":
    main()
