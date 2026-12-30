# 記録

## 2026-12-30 — コマンドライン（cli）のテストを足した

### やったこと
- `tests/test_cli.py`（4 件）: 結果の画像と CSV が保存される／日本語のファイル名・フォルダ名が通り、画像でないファイルは無視される／読めない画像は飛ばして、1 枚も測れなければ終了コード 1／マーカーのない画像は飛ばして、ほかの画像は測る（1 枚でも測れれば 0）
- コードは変えていない

### 詰まったこと
- この環境には opencv が入っていなかったので、`pip install opencv-python-headless numpy pytest` で入れた。`pixi` は使っていない。`PYTHONPATH=src` を付けて実行した
- Windows の自動テストでの動きは、この回では確かめていない（GitHub Actions に任せる）

### 結果
- `PYTHONPATH=src python -m pytest -q` 20 件すべて合格（前は 16 件）
