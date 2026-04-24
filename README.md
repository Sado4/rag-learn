# rag-learn

RAG (Retrieval-Augmented Generation) を **抽象化の薄いところから段階的に** 学ぶためのサンプル集。

Phase 1〜4 に分けて、裸のベクトル検索から始めて、LLM接続 → Vector DB → Hybrid Search + Rerank までを段階的に肉付けする構成にしている。

## 全体像

| Phase | 実装 | 学べること |
| --- | --- | --- |
| [1](phase1_naive_rag.py) | numpy + Embedding | ベクトル検索の中身は **cosine類似度の内積計算だけ** |
| [2](phase2_rag_with_llm.py) | + Ollama (LLM) | RAG = 検索 + プロンプト + 生成 |
| [2b](phase2b_with_threshold.py) | + スコア閾値 | ハルシネーション対策 = LLMに資料を渡さない |
| [3](phase3_chroma.py) | Chroma に置換 | Vector DB の価値 = 永続化 + メタデータフィルタ + 索引 |
| [4](phase4_hybrid_rerank.py) | + BM25 + RRF + Rerank | 意味検索は万能ではない。BM25が勝つケースもある |

## 使用技術

- **Embedding:** [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)
- **LLM:** [Ollama](https://ollama.com/) + `qwen2.5:3b` (ローカル)
- **Vector DB:** [Chroma](https://www.trychroma.com/)
- **Keyword Search:** [rank-bm25](https://github.com/dorianbrown/rank_bm25) + [janome](https://mocobeta.github.io/janome/)
- **Reranker:** [hotchpotch/japanese-reranker-cross-encoder-xsmall-v1](https://huggingface.co/hotchpotch/japanese-reranker-cross-encoder-xsmall-v1)
- **Package Manager:** [uv](https://docs.astral.sh/uv/)

## セットアップ

### 1. uv のインストール

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Ollama のインストールとモデル取得

```bash
brew install ollama
brew services start ollama
ollama pull qwen2.5:3b
```

### 3. 依存関係の取得

```bash
uv sync
```

## 実行

各Phaseを順番に動かせる。

```bash
uv run python phase1_naive_rag.py
uv run python phase2_rag_with_llm.py
uv run python phase2b_with_threshold.py
uv run python phase3_chroma.py
uv run python phase4_hybrid_rerank.py
```

初回はモデルのダウンロードで時間がかかる（Embeddingモデル約120MB、Rerankerモデル約30MB）。2回目以降は数秒で起動する。

## サンプルデータ

[sample_data.py](sample_data.py) に架空の会社「アクメ株式会社」の社内規定10件が入っている。LLMが学習時点で絶対に知らない情報を題材にすることで、RAGが機能しているかを明確に判定できるようにしている。

## 主な学び

### Phase 1 で気付けること

- ベクトル検索は内積計算1行で書ける
- 質問「有給はいつから？」に対して、**正解が2位**に落ちるケースがある（Phase 4 まで残る課題）

### Phase 2 で気付けること

- Top-Kに正解があれば、LLMが救ってくれる
- プロンプトで「資料にない場合は『わかりません』」と書いても、軽量LLMは守らずハルシネーションする

### Phase 2b で気付けること

- ハルシネーション対策の最強手段は「そもそもLLMに資料を渡さない」
- スコア閾値で採用資料ゼロなら、LLMを呼ばずに定型文で返す

### Phase 3 で気付けること

- Chroma に置き換えても検索ロジック自体は変わらない
- Vector DB の本当の価値は「永続化 + メタデータフィルタ + HNSW索引」
- 10件程度では索引の恩恵は実感できない（大規模で効く）

### Phase 4 で気付けること

- BM25（古典的キーワード検索）が意味検索に勝つケースがある
- Hybrid Search は RRF でスコアを融合する
- Reranker は強いモデル（2GB級）でないと効きにくい
- 個別戦略が完璧でなくても、LLM段階で救われる
