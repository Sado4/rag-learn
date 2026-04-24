"""
Phase 3: numpy配列 → Chroma（Vector DB）に置き換える

Phase 2bでは numpy配列で全ベクトルを持っていた。これを実際のVector DB
（Chroma）に置き換える。同じ結果が返ること、かつ次の「3つのメリット」が
手に入ることを体感する。

1. 永続化: 一度インデックス化したら次回以降は再計算不要（ディスク保存）
2. メタデータフィルタ: 「休暇カテゴリの資料だけ検索」などが可能
3. 索引（HNSW）: 大規模データでも高速な近似最近傍探索

※ データ件数10件なのでHNSWの恩恵は実感できない。大規模時に効く。
"""

from pathlib import Path

import chromadb
import ollama
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from sample_data import DOCUMENTS

LLM_MODEL = "qwen2.5:3b"
EMBED_MODEL = "intfloat/multilingual-e5-small"
CHROMA_DIR = Path(__file__).parent / "chroma_db"  # 永続化先ディレクトリ
COLLECTION_NAME = "acme_handbook"
TOP_K = 3
SCORE_THRESHOLD = 0.78

# 各ドキュメントにメタデータを付与する
# 実運用では「部署」「公開範囲」「更新日」などをここに入れてフィルタする
DOC_METADATA: list[dict[str, str]] = [
    {"category": "休暇", "topic": "有給付与"},         # 0
    {"category": "勤務", "topic": "在宅勤務"},         # 1
    {"category": "経費", "topic": "出張経費"},         # 2
    {"category": "ツール", "topic": "コミュニケーション"},  # 3
    {"category": "福利厚生", "topic": "昼食補助"},      # 4
    {"category": "福利厚生", "topic": "健康診断"},      # 5
    {"category": "勤務", "topic": "副業"},            # 6
    {"category": "学習", "topic": "勉強会"},          # 7
    {"category": "休暇", "topic": "産休育休"},        # 8
    {"category": "休暇", "topic": "退職時有給"},      # 9
]


def get_or_build_collection(
    client: chromadb.ClientAPI, embed_model: SentenceTransformer
) -> chromadb.Collection:
    """
    Chromaのコレクションを取得（なければ作成+インデックス化）。

    ポイント: 2回目以降の起動では既存コレクションを使うだけ。
    ベクトル化（重い処理）はスキップされ、一瞬で立ち上がる。
    """
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        print(f"[Chroma] 既存コレクション `{COLLECTION_NAME}` を利用（インデックス再計算なし）")
        return client.get_collection(COLLECTION_NAME)

    print(f"[Chroma] コレクション `{COLLECTION_NAME}` を新規作成してインデックス化...")
    # cosine類似度で検索する指定（デフォルトはL2距離なので明示する）
    collection = client.create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )

    # 外部でベクトル計算してChromaに渡す（埋め込みモデルを自分で管理する方針）
    passages = [f"passage: {d}" for d in DOCUMENTS]
    embeddings = embed_model.encode(passages, normalize_embeddings=True).tolist()

    collection.add(
        ids=[f"doc_{i}" for i in range(len(DOCUMENTS))],
        documents=DOCUMENTS,
        embeddings=embeddings,
        metadatas=DOC_METADATA,
    )
    return collection


def query_chroma(
    collection: chromadb.Collection,
    embed_model: SentenceTransformer,
    question: str,
    top_k: int = TOP_K,
    where: dict | None = None,
) -> list[tuple[str, float, dict]]:
    """
    Chromaに質問ベクトルを投げて上位K件を取得。

    `where` にメタデータフィルタを渡すと、該当カテゴリの文書だけから検索する。
    例: where={"category": "休暇"}
    """
    q_vec = embed_model.encode(f"query: {question}", normalize_embeddings=True).tolist()
    result = collection.query(
        query_embeddings=[q_vec],
        n_results=top_k,
        where=where,
    )
    # Chromaは距離（distance）で返す。cosine距離 = 1 - cosine類似度 なので反転
    docs = result["documents"][0]
    distances = result["distances"][0]
    metadatas = result["metadatas"][0]
    return [(doc, 1.0 - dist, meta) for doc, dist, meta in zip(docs, distances, metadatas)]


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


def ask(
    collection: chromadb.Collection,
    embed_model: SentenceTransformer,
    question: str,
    where: dict | None = None,
) -> None:
    print("=" * 70)
    print(f"質問: {question}")
    if where:
        print(f"フィルタ: {where}")
    print("=" * 70)

    hits = query_chroma(collection, embed_model, question, where=where)

    print("[検索結果]")
    passed: list[str] = []
    for rank, (doc, score, meta) in enumerate(hits, start=1):
        mark = "✅" if score >= SCORE_THRESHOLD else "⛔"
        print(f"  {mark} [{rank}] score={score:.3f} cat={meta['category']:5} {doc[:40]}...")
        if score >= SCORE_THRESHOLD:
            passed.append(doc)

    if not passed:
        print("\n[最終回答] 資料に記載がありません。\n")
        return

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": build_prompt(question, passed)}],
        options={"temperature": 0.1},
    )
    print(f"\n[最終回答]\n{response['message']['content']}\n")


def main() -> None:
    print(f"[準備] Embeddingモデル `{EMBED_MODEL}` をロード中...")
    embed_model = SentenceTransformer(EMBED_MODEL)

    # PersistentClient を使えばディスクに保存される → 再起動してもデータが残る
    CHROMA_DIR.mkdir(exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False)
    )

    collection = get_or_build_collection(client, embed_model)
    print(f"[Chroma] 登録済みドキュメント数: {collection.count()}\n")

    # 通常の検索（Phase 2bと同じ結果が出るはず）
    ask(collection, embed_model, "有給休暇っていつからもらえる？")
    ask(collection, embed_model, "ラーメンはどこで食べられる？")  # 閾値で弾かれるはず

    # メタデータフィルタのデモ: 「福利厚生カテゴリ」だけから検索する
    # → 「有給」は category="休暇" なので今回のフィルタでは引かれない
    ask(
        collection,
        embed_model,
        "補助って何がある？",
        where={"category": "福利厚生"},
    )


if __name__ == "__main__":
    main()
