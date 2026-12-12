"""
We will not normalize any words, stop words etc.
Step:
 1. Create an inverted index
    - dict(term, list((Document, term Count)
    - N = total number of documents
 2. Calculate tf-idf of each term
    - tf = term frequency = make use of above dict
    - idf = N / df(t)
        - we already have N
        - we need to find df(t) using above dict. Count list of each term in dict
    - tf * idf for each term in each document
 3. Calculate query tf-idf
    - tf is term count (easy)
    - idf is fetched from 2 step for each term
    - tf * idf for each term
"""
import math
from collections import defaultdict

import nltk

from src.index import CSIndex, TfSummary, IdfSummary

nltk.download("punkt_tab")
nltk.download("stopwords")
from nltk.corpus import stopwords

documents: list[str] = [
    "Coffee is grown in tropical regions. The coffee plant produces red cherries.",
    "Espresso is a strong coffee made by forcing hot water through ground beans.",
    "Tea and coffee are the most popular hot drinks in the world.",
    "Green beans are roasted to develop flavor. Dark roast beans taste bitter.",
    "A latte combines espresso with steamed milk, while a cappuccino adds foam.",
    "Cold brew coffee steeps ground beans in cold water for many hours."
]

STOPWORDS_ENG = set(stopwords.words("english"))


def _preprocess(text: str) -> list[str]:
    tokens_lc_s = [token
                   for token in [tk.lower() for tk in nltk.word_tokenize(text)]
                   if token not in STOPWORDS_ENG and token.isalnum()]
    return tokens_lc_s


def _idf(index: CSIndex):
    for term, inner_dict in index.metadata.items():
        idf = math.log(index.total_docs / len(inner_dict))
        inner_dict["idf"] = inner_dict.get("idf", IdfSummary(idf=idf))
        ## todo: need to update idf


def _calculate_tf_idf(index: CSIndex):
    """Calculate term frequency for each document. d, d+1"""
    _idf(index)
    # for term, inner_dict in index.metadata.items():
    #     idf = inner_dict.get("idf", 0)
    #     for document_index, count in inner_dict.items():
    #         tf = count
    #         tfidf = tf * idf
    #         inner_dict.
    #         print(f"TF-IDF of term: {term} in {document_index} tf={tf} idf={idf}. tfidf={tfidf}")


def _create_inverted_index(documents: list[str]):
    # document - term: {doc_id: count}
    index = CSIndex()
    for document_index, document in enumerate(documents, start=1):
        # print(f"Parsing document {document_index}/{len(documents)} for creating inverted index")
        tokens = _preprocess(document)
        for term in tokens:
            doc_key = f"doc_{document_index}"
            term_dict = index.metadata.setdefault(term, {})
            tf_summary = term_dict.get(doc_key, TfSummary())
            tf_summary.tf = tf_summary.tf + 1
            term_dict[doc_key] = term_dict.get(doc_key, tf_summary)
    index.total_docs = len(documents)
    _calculate_tf_idf(index)
    print(index)


if __name__ == "__main__":
    _create_inverted_index(documents)
