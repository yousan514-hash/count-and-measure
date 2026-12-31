# 作業の記録

## 2026-12-31 — 硬貨を物差しにする測り方（ref_mm）と keep_edge をテストで固めた

### やったこと
- `tests/test_ref_mm.py` を足した（5 件）: 一番大きい物／小さい物を物差しにする、物が無いとき、縁に触れた物の扱い（keep_edge）、読む順の番号
- コードは変えていない

### 詰まったこと
- この環境に OpenCV が入っておらず、収集の段階でテストが全部落ちた。`pip install opencv-python-headless numpy pytest` で直った
- `PYTHONPATH=src` を付けないと `count_and_measure` が見つからない（READMEの手順どおり）

### 次
- 開いている PR #1（cli のテスト）と、この PR の LOG.md は同じファイルを新しく作るので、取り込むときに片方を直す
