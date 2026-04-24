"""
Phase 2b: スコア閾値でハルシネーションを抑える

Phase 2 で「ラーメンはどこで食べられる？」という資料にない質問に対して、
LLMが勝手に補完してハルシネーションを起こした問題への対策。

対策:
1. 検索スコアが閾値（SCORE_THRESHOLD）未満のドキュメントは採用しない
2. 採用できる資料が0件ならLLMを呼ばずに定型文で返す
3. 資料がある場合も、LLMには「閾値を超えた高スコア資料しか」渡さない
"""

import numpy as np
import ollama
from sentence_transformers import SentenceTransformer

from sample_data import DOCUMENTS

LLM_MODEL = "qwen2.5:3b"
EMBED_MODEL = "intfloat/multilingual-e5-small"
TOP_K = 3

# 閾値。e5-small + cosine類似度での経験値。
# Phase 2の結果から、正解を含む質問は 0.88+、資料にない質問は 0.75 以下だった。
# なので 0.78 を境界にする。実運用では評価データセットで調整するのが正道。
SCORE_THRESHOLD = 0.78

NO_ANSWER = "この質問に関する記載が社内資料にありません。人事にお問い合わせください。"


def build_prompt(question: str, contexts: list[str]) -> str:
    context_block = "\n".join(
        f"[{i + 1}] {ctx}" for i, ctx in enumerate(contexts)
    )
    return f"""あなたはアクメ株式会社の社内AIアシスタントです。
以下の「参考資料」のみに基づいて質問に答えてください。
資料に書かれていない情報は、決して推測で補わず「資料に記載がありません」と答えてください。
回答の末尾に、根拠として使った資料の番号を [1][2] のように示してください。

# 参考資料
{context_block}

# 質問
{question}

# 回答
"""


def retrieve_with_threshold(
    model: SentenceTransformer,
    doc_embeddings: np.ndarray,
    question: str,
    top_k: int = TOP_K,
    threshold: float = SCORE_THRESHOLD,
) -> tuple[list[tuple[int, float, str]], list[tuple[int, float, str]]]:
    """
    Top-Kを取得し、閾値でふるい分けて返す。

    Returns:
        passed:   閾値を超えた（= LLMに渡す）ヒット
        filtered: 閾値を下回った（= 参考表示用だけの）ヒット
    """
    q_vec = model.encode(f"query: {question}", normalize_embeddings=True)
    scores = doc_embeddings @ q_vec
    top_indices = np.argsort(scores)[::-1][:top_k]

    passed: list[tuple[int, float, str]] = []
    filtered: list[tuple[int, float, str]] = []
    for i in top_indices:
        entry = (int(i), float(scores[i]), DOCUMENTS[i])
        if scores[i] >= threshold:
            passed.append(entry)
        else:
            filtered.append(entry)
    return passed, filtered


def answer(
    embed_model: SentenceTransformer,
    doc_embeddings: np.ndarray,
    question: str,
) -> str:
    passed, filtered = retrieve_with_threshold(embed_model, doc_embeddings, question)

    print("[検索結果]")
    for rank, (_, score, text) in enumerate(passed, start=1):
        print(f"  ✅ [{rank}] score={score:.3f} {text[:45]}...")
    for rank, (_, score, text) in enumerate(filtered, start=len(passed) + 1):
        print(f"  ⛔ [{rank}] score={score:.3f} {text[:45]}... (閾値{SCORE_THRESHOLD}未満)")

    # 閾値を超える資料が1件もなければ、LLMを呼ばずに定型文で返す
    # → LLMに余計な推測をさせないのが最も確実な防衛策
    if not passed:
        print("\n[判定] 十分な確信度の資料が見つからず。LLMはスキップ。")
        return NO_ANSWER

    prompt = build_prompt(question, [text for _, _, text in passed])
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.1},
    )
    return response["message"]["content"]


def main() -> None:
    print(f"[準備] Embeddingモデル `{EMBED_MODEL}` をロード中...")
    embed_model = SentenceTransformer(EMBED_MODEL)
    doc_embeddings = embed_model.encode(
        [f"passage: {d}" for d in DOCUMENTS], normalize_embeddings=True
    )
    print(f"[準備] {len(DOCUMENTS)}件インデックス化完了 / 閾値={SCORE_THRESHOLD}\n")

    questions = [
        "有給休暇っていつからもらえる？",         # 正常系
        "子育て中だけど在宅勤務どこまでできる？",  # 正常系
        "ラーメンはどこで食べられる？",           # 資料にない → 閾値で止まるはず
        "駐車場はどこにある？",                  # 資料にない → 閾値で止まるはず
    ]

    for q in questions:
        print("=" * 70)
        print(f"質問: {q}")
        print("=" * 70)
        result = answer(embed_model, doc_embeddings, q)
        print(f"\n[最終回答]\n{result}\n")


if __name__ == "__main__":
    main()
