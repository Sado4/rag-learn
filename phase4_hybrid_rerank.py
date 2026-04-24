"""
Phase 4: Hybrid Search + Rerank

Phase 1〜3 でずっと残っていた問題:
質問「有給休暇っていつからもらえる？」に対して、
  [1] 退職時の有給休暇...     ← 的外れ
  [2] 有給休暇は入社初日から... ← 正解なのに2位
になる。これを解決する。

対策:
1. Hybrid Search: ベクトル検索 + BM25（キーワード検索）をRRFで統合
   → 「いつから」という語が含まれる文書を押し上げる効果
2. Rerank: 候補を広めに取り（Top-10）、Cross-Encoderで再採点 → 上位N件に絞る
   → ベクトルの「意味が近い」より厳密な「質問と文書の関連性」で並べ直す
"""

from typing import Iterable

import numpy as np
import ollama
from janome.tokenizer import Tokenizer
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from sample_data import DOCUMENTS

LLM_MODEL = "qwen2.5:3b"
EMBED_MODEL = "intfloat/multilingual-e5-small"
# 日本語対応の軽量Reranker（約30MB）
RERANK_MODEL = "hotchpotch/japanese-reranker-cross-encoder-xsmall-v1"

CANDIDATE_K = 10   # 一次検索で拾う候補数（広めに取る）
FINAL_K = 3        # Rerank後の最終件数


def tokenize_ja(text: str, tokenizer: Tokenizer) -> list[str]:
    """日本語文を形態素に分割（BM25の前処理）"""
    return [t.surface for t in tokenizer.tokenize(text)]


def reciprocal_rank_fusion(
    rankings: Iterable[list[int]], k: int = 60
) -> dict[int, float]:
    """
    RRF: 複数の検索結果（ランキング）を融合する定番手法。

    各検索結果で「順位が高い = スコアが高い」とみなし、
    score(doc) = Σ 1 / (k + rank) を全ランキング横断で足す。

    スコア値そのものに依存しないので、ベクトル検索のcos類似度（0〜1）と
    BM25のスコア（0〜数十）のように単位が違うものを安全に統合できる。
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


def vector_search(
    embed_model: SentenceTransformer,
    doc_embeddings: np.ndarray,
    question: str,
    top_k: int,
) -> list[int]:
    q_vec = embed_model.encode(f"query: {question}", normalize_embeddings=True)
    scores = doc_embeddings @ q_vec
    return np.argsort(scores)[::-1][:top_k].tolist()


def bm25_search(
    bm25: BM25Okapi, tokenizer: Tokenizer, question: str, top_k: int
) -> list[int]:
    tokens = tokenize_ja(question, tokenizer)
    scores = bm25.get_scores(tokens)
    return np.argsort(scores)[::-1][:top_k].tolist()


def hybrid_search(
    embed_model: SentenceTransformer,
    doc_embeddings: np.ndarray,
    bm25: BM25Okapi,
    tokenizer: Tokenizer,
    question: str,
    top_k: int,
) -> list[int]:
    """RRFでベクトル検索とBM25を融合"""
    vec_rank = vector_search(embed_model, doc_embeddings, question, top_k=top_k)
    bm_rank = bm25_search(bm25, tokenizer, question, top_k=top_k)
    fused = reciprocal_rank_fusion([vec_rank, bm_rank])
    return sorted(fused.keys(), key=lambda i: fused[i], reverse=True)[:top_k]


def rerank(
    reranker: CrossEncoder,
    question: str,
    candidate_ids: list[int],
    top_k: int,
) -> list[tuple[int, float]]:
    """Cross-Encoderで質問×文書ペアを再採点"""
    pairs = [(question, DOCUMENTS[i]) for i in candidate_ids]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(candidate_ids, scores), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


def build_prompt(question: str, contexts: list[str]) -> str:
    ctx = "\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    return f"""あなたはアクメ株式会社の社内AIアシスタントです。
以下の「参考資料」のみに基づいて質問に答えてください。
資料に書かれていない情報は、決して推測で補わず「資料に記載がありません」と答えてください。
回答の末尾に、根拠として使った資料の番号を [1][2] のように示してください。

# 参考資料
{ctx}

# 質問
{question}

# 回答
"""


def print_ranking(title: str, ids: list[int]) -> None:
    print(f"\n  【{title}】")
    for rank, i in enumerate(ids[:5], start=1):
        print(f"    [{rank}] doc_{i}: {DOCUMENTS[i][:40]}...")


def main() -> None:
    print(f"[準備] Embedding: `{EMBED_MODEL}`")
    embed_model = SentenceTransformer(EMBED_MODEL)
    doc_embeddings = embed_model.encode(
        [f"passage: {d}" for d in DOCUMENTS], normalize_embeddings=True
    )

    print(f"[準備] Reranker: `{RERANK_MODEL}` (初回のみダウンロード)")
    reranker = CrossEncoder(RERANK_MODEL)

    print("[準備] BM25インデックスを構築（janome で形態素解析）")
    tokenizer = Tokenizer()
    tokenized_docs = [tokenize_ja(d, tokenizer) for d in DOCUMENTS]
    bm25 = BM25Okapi(tokenized_docs)
    print()

    # 問題の質問（Phase 1から正解が2位のまま）で検索戦略ごとに比較
    question = "有給休暇っていつからもらえる？"
    print("=" * 70)
    print(f"質問: {question}")
    print("=" * 70)

    # 戦略1: ベクトル検索のみ (Phase 1〜3と同じ)
    vec_only = vector_search(embed_model, doc_embeddings, question, top_k=CANDIDATE_K)
    print_ranking("戦略1: ベクトル検索のみ", vec_only)

    # 戦略2: BM25のみ
    bm_only = bm25_search(bm25, tokenizer, question, top_k=CANDIDATE_K)
    print_ranking("戦略2: BM25のみ", bm_only)

    # 戦略3: Hybrid (RRFで融合)
    hybrid = hybrid_search(
        embed_model, doc_embeddings, bm25, tokenizer, question, top_k=CANDIDATE_K
    )
    print_ranking("戦略3: Hybrid (ベクトル + BM25)", hybrid)

    # 戦略4: Hybrid → Rerank (最終版)
    reranked = rerank(reranker, question, hybrid, top_k=FINAL_K)
    reranked_ids = [i for i, _ in reranked]
    print_ranking("戦略4: Hybrid → Rerank (最終)", reranked_ids)
    for i, score in reranked:
        print(f"         rerank_score={score:+.3f}  doc_{i}")

    # 最終結果でLLM回答を生成
    contexts = [DOCUMENTS[i] for i in reranked_ids]
    print("\n" + "-" * 70)
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": build_prompt(question, contexts)}],
        options={"temperature": 0.1},
    )
    print(f"[LLM最終回答]\n{response['message']['content']}\n")


if __name__ == "__main__":
    main()
