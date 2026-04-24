"""
Phase 2: RAG = 検索 + 生成

Phase 1の「検索」に、Ollama経由のLLM（qwen2.5:3b）による「回答生成」を繋ぐ。
これで本物のRAGが完成する。

重要なのは「LLMに検索結果を渡して、それだけを根拠に答えさせる」こと。
これを「グラウンディング」と呼び、ハルシネーションを抑える鍵になる。
"""

import numpy as np
import ollama
from sentence_transformers import SentenceTransformer

from sample_data import DOCUMENTS

LLM_MODEL = "qwen2.5:3b"
EMBED_MODEL = "intfloat/multilingual-e5-small"
TOP_K = 3


def build_prompt(question: str, contexts: list[str]) -> str:
    """
    検索結果をLLM用のプロンプトに組み立てる。

    ポイント:
    - 各資料を [1], [2] のように番号付きで渡す → LLMが出典を示せる
    - 「資料にない場合は『わかりません』」と明示 → ハルシネーション抑止
    - 「推測せず」も明示 → 一般知識で埋めるのを防ぐ
    """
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


def retrieve(
    model: SentenceTransformer,
    doc_embeddings: np.ndarray,
    question: str,
    top_k: int = TOP_K,
) -> list[tuple[int, float, str]]:
    """Phase 1と同じ検索処理。上位K件を (index, score, text) で返す。"""
    q_vec = model.encode(f"query: {question}", normalize_embeddings=True)
    scores = doc_embeddings @ q_vec
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(int(i), float(scores[i]), DOCUMENTS[i]) for i in top_indices]


def generate(prompt: str) -> str:
    """Ollama経由でLLMに問い合わせ、回答テキストを返す。"""
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.1},  # 事実ベース回答なので低めに
    )
    return response["message"]["content"]


def main() -> None:
    # インデックス構築（Phase 1と同じ）
    print(f"[準備] Embeddingモデル `{EMBED_MODEL}` をロード中...")
    embed_model = SentenceTransformer(EMBED_MODEL)
    doc_embeddings = embed_model.encode(
        [f"passage: {d}" for d in DOCUMENTS], normalize_embeddings=True
    )
    print(f"[準備] {len(DOCUMENTS)}件のドキュメントをインデックス化完了\n")

    questions = [
        "有給休暇っていつからもらえる？",
        "子育て中だけど在宅勤務どこまでできる？",
        "競合他社で副業していい？",
        "ラーメンはどこで食べられる？",  # わざと資料にない質問
    ]

    for q in questions:
        print("=" * 70)
        print(f"質問: {q}")
        print("=" * 70)

        # 1. 検索
        hits = retrieve(embed_model, doc_embeddings, q)
        print("\n[検索結果]")
        for rank, (_, score, text) in enumerate(hits, start=1):
            print(f"  [{rank}] score={score:.3f} {text[:50]}...")

        # 2. プロンプト構築
        prompt = build_prompt(q, [text for _, _, text in hits])

        # 3. LLMで回答生成
        print(f"\n[LLM回答（{LLM_MODEL}）]")
        answer = generate(prompt)
        print(answer)
        print()


if __name__ == "__main__":
    main()
