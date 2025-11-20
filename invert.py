# invert.py
# Name - Maaz Kashif

import re
import json
import math
from nltk.stem import PorterStemmer

# file paths
CACM_FILE = "cacm.all"
STOP_FILE = "stopwords.txt"
INDEX_FILE = "inverted_index.json"
DOC_STATS_FILE = "doc_stats.json"

def load_stopwords(path):
    with open(path, "r") as f:
        return set(w.strip().lower() for w in f if w.strip())

def tokenize(text):
    text = text.lower()
    return re.findall(r"[a-z0-9]+", text)

def parse_cacm(path):
    """Parse CACM collection and return dict {docID: (title, author, text)}"""
    docs = {}
    current_id, title, author, text, summary = None, "", "", "", ""
    with open(path, "r", errors="ignore") as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(".I"):
                if current_id:
                    docs[current_id] = {"title": title, "author": author, "text": text, "summary": summary}
                current_id = line.split()[1]
                title, author, text, summary = "", "", "", ""
            elif line.startswith(".T"):
                section = "T"
            elif line.startswith(".A"):
                section = "A"
            elif line.startswith(".W"):
                section = "W"
            elif line.startswith(".X"):
                section = "X"
            else:
                if "section" in locals():
                    if section == "T":
                        title += line + " "
                    elif section == "A":
                        author += line + " "
                    elif section == "W":
                        text += line + " "
                    elif section == "X":
                        summary += line + " "
        if current_id:
            docs[current_id] = {"title": title, "author": author, "text": text, "summary": summary}
    return docs

def build_index(docs, stopwords):
    ps = PorterStemmer()
    index = {}
    doc_lengths = {}

    for doc_id, content in docs.items():
        words = [w for w in tokenize(content["text"]) if w not in stopwords]
        words = [ps.stem(w) for w in words]

        tf = {}
        for w in words:
            tf[w] = tf.get(w, 0) + 1

        # add to index
        for term, freq in tf.items():
            if term not in index:
                index[term] = {}
            index[term][doc_id] = freq

    # compute tf-idf and doc norms
    N = len(docs)
    for term, posting in index.items():
        df = len(posting)
        idf = math.log10(N / df)
        for doc_id, freq in posting.items():
            w_td = (1 + math.log10(freq)) * idf
            doc_lengths[doc_id] = doc_lengths.get(doc_id, 0) + w_td ** 2

    for doc_id in doc_lengths:
        doc_lengths[doc_id] = math.sqrt(doc_lengths[doc_id])

    return index, doc_lengths

def main():
    stopwords = load_stopwords(STOP_FILE)
    print("Stopwords loaded:", len(stopwords))
    print("Parsing CACM collection...")
    docs = parse_cacm(CACM_FILE)
    print(f"Parsed {len(docs)} documents.")
    print("Building inverted index...")
    index, doc_lengths = build_index(docs, stopwords)
    print("Saving index files...")
    with open(INDEX_FILE, "w") as f:
        json.dump(index, f)
    with open(DOC_STATS_FILE, "w") as f:
        json.dump(doc_lengths, f)
    print("Indexing done.")

if __name__ == "__main__":
    main()
