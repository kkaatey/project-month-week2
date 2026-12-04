import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from search_engine import build_search_engine


def export_artifacts(data_dir, output_dir):
    engine = build_search_engine(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    engine.catalog.to_parquet(output_dir / "catalog.parquet", index=False)
    sparse.save_npz(output_dir / "catalog_tfidf.npz", engine.matrix)
    model = {
        "vocabulary": {word: int(i) for word, i in engine.vectorizer.vocabulary_.items()},
        "idf": engine.vectorizer.idf_.tolist(),
    }
    (output_dir / "tfidf.json").write_text(json.dumps(model, ensure_ascii=False), encoding="utf-8")
    print(f"Карточек в индексе {len(engine.catalog)}")


def load_catalog(path):
    return pd.read_parquet(path / "catalog.parquet")


def load_index(path):
    model = json.loads((path / "tfidf.json").read_text(encoding="utf-8"))
    vectorizer = TfidfVectorizer(
        lowercase=False, ngram_range=(1, 2), sublinear_tf=True,
        vocabulary=model["vocabulary"],
    )
    vectorizer.idf_ = np.asarray(model["idf"])
    matrix = sparse.load_npz(path / "catalog_tfidf.npz").tocsr()
    if matrix.shape[1] != len(model["vocabulary"]):
        raise ValueError("Словарь не соответствует матрице")
    return vectorizer, matrix


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сохранить каталог и индекс TF-IDF")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    export_artifacts(args.data_dir, args.output_dir)
