import os
import glob
import logging
from typing import List

try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
    import faiss
except Exception:
    SentenceTransformer = None
    faiss = None
    np = None

KNOWLEDGE_DIR = os.path.join(os.path.dirname(__file__), "..", "knowledge")


class SimpleRAG:
    """
    Very small retrieval helper over knowledge/*.txt.
    If sentence-transformers/faiss are available, uses vector search.
    Otherwise returns the first few matching files as a fallback.
    """

    def __init__(self, knowledge_dir: str = KNOWLEDGE_DIR):
        self.knowledge_dir = knowledge_dir
        self.docs = []          # list[dict]: {"id", "text", "path"}
        self.model = None
        self.embeddings = None
        self.index = None
        self._load_docs()
        self._build_index()

    def _load_docs(self):
        self.docs = []
        patterns = [
            os.path.join(self.knowledge_dir, "**", "*.txt"),
            os.path.join(self.knowledge_dir, "**", "*.md"),
        ]
        files = []
        for p in patterns:
            files.extend(glob.glob(p, recursive=True))

        if not files:
            logging.warning(f"[RAG] No documents found under {self.knowledge_dir}")
            return

        for i, path in enumerate(files):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read().strip()
                if text:
                    self.docs.append({"id": i, "path": path, "text": text})
            except Exception as e:
                logging.warning(f"[RAG] Failed reading {path}: {e}")

        logging.info(f"[RAG] Loaded {len(self.docs)} docs from {self.knowledge_dir}")

    def _build_index(self):
        if not self.docs:
            return
        if SentenceTransformer is None or faiss is None:
            logging.warning("[RAG] sentence-transformers/faiss not available. "
                            "Will fall back to simple substring search.")
            return

        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        texts = [d["text"] for d in self.docs]
        self.embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)

        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(self.embeddings)
        logging.info(f"[RAG] Built FAISS index with {self.index.ntotal} vectors.")

    def retrieve(self, query: str, k: int = 3) -> List[str]:
        """
        Returns a list of up to k short text snippets.
        """
        if not self.docs:
            return []

        # Vector search path
        if self.index is not None and self.model is not None and np is not None:
            q_emb = self.model.encode([query], convert_to_numpy=True)
            D, I = self.index.search(q_emb, min(k, len(self.docs)))
            out = []
            for idx in I[0]:
                if 0 <= idx < len(self.docs):
                    out.append(self.docs[idx]["text"])
            logging.info(f"[RAG] Retrieved {len(out)} docs for query '{query}'")
            return out

        # Fallback: simple substring search by filename
        query_lower = query.lower()
        hits = []
        for d in self.docs:
            name = os.path.basename(d["path"]).lower()
            if query_lower in name:
                hits.append(d["text"])
            if len(hits) >= k:
                break

        if not hits:  # still nothing? just return first few docs
            hits = [d["text"] for d in self.docs[:k]]

        logging.info(f"[RAG] Fallback retrieve -> {len(hits)} docs for '{query}'")
        return hits


# Create a global retriever instance
rag = SimpleRAG()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    samples = rag.retrieve("uterus", k=2)
    print("RAG sample for 'uterus':")
    for i, t in enumerate(samples, 1):
        print(f"[{i}] {t[:200]}{'...' if len(t) > 200 else ''}")
