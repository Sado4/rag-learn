"""
Phase 1: 裸のRAG — 抽象化ゼロで「検索」の中身を理解する

ライブラリ: sentence-transformers（埋め込み） + numpy（類似度計算）のみ
Vector DBも LangChain も使わない。全部自前で書くことで、RAGの検索部分の
仕組みが完全に見える状態にする。
"""

import numpy as np
from sentence_transformers import SentenceTransformer

from sample_data import DOCUMENTS


def main() -> None:
    # ========================================
    # STEP 1: Embeddingモデルをロード
    # ========================================
    # 日本語対応の多言語モデル。384次元のベクトルを出力する軽量モデル。
    # 初回実行時はモデルがダウンロードされる（約120MB）。
    print("[1] Embeddingモデルをロード中...")
    model = SentenceTransformer("intfloat/multilingual-e5-small")

    # ========================================
    # STEP 2: 全ドキュメントをベクトル化（インデックス構築）
    # ========================================
    # e5系モデルは "passage: " というprefixを付けて文書を埋め込むのが推奨仕様。
    # これを怠ると精度が落ちる（モデル固有の作法）。
    print(f"[2] {len(DOCUMENTS)}件のドキュメントをベクトル化中...")
    passages = [f"passage: {doc}" for doc in DOCUMENTS]
    doc_embeddings = model.encode(passages, normalize_embeddings=True)
    # doc_embeddings.shape は (10, 384)
    # 10件のドキュメントが、それぞれ384次元のベクトルになった
    print(f"    ベクトルの形状: {doc_embeddings.shape}")
    print(f"    1件目の先頭5次元: {doc_embeddings[0][:5]}")

    # ========================================
    # STEP 3: 質問を受け付けて検索する
    # ========================================
    questions = [
        "有給休暇っていつからもらえる？",
        "在宅勤務のルールは？",
        "出張のホテル代っていくらまで出る？",
    ]

    for q in questions:
        print("\n" + "=" * 60)
        print(f"質問: {q}")
        print("=" * 60)

        # 質問もベクトル化（e5系は質問には "query: " prefix）
        q_vec = model.encode(f"query: {q}", normalize_embeddings=True)

        # コサイン類似度 = 正規化済みベクトル同士の内積
        # これがベクトル検索の数学的実体。1行で終わる。
        scores = doc_embeddings @ q_vec  # shape: (10,)

        # スコアが高い順に上位3件を取得
        top_k = 3
        top_indices = np.argsort(scores)[::-1][:top_k]

        print(f"\n上位{top_k}件の検索結果:")
        for rank, idx in enumerate(top_indices, start=1):
            print(f"  [{rank}] score={scores[idx]:.4f}")
            print(f"      → {DOCUMENTS[idx]}")


if __name__ == "__main__":
    main()
