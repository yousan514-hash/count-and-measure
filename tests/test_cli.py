"""コマンドライン（cli.main）のテスト: 結果の保存・飛ばし方・終了コード・日本語のパス。"""
import csv

import cv2
import numpy as np

from count_and_measure.cli import main
from count_and_measure.make_samples import make_sample


def _save(path, image):
    ok, buf = cv2.imencode(".png", image)
    assert ok
    buf.tofile(str(path))  # 日本語のパスでも書けるようにバイト列で書く


def _rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.reader(f))


def test_measure_one_image_writes_csv_and_picture(tmp_path, capsys):
    img, meta = make_sample(1)
    _save(tmp_path / "a.png", img)
    out = tmp_path / "out"

    assert main([str(tmp_path / "a.png"), "--out", str(out)]) == 0

    assert (out / "a_result.png").exists()
    rows = _rows(out / "a.csv")
    assert len(rows) - 1 == meta["count"]  # 見出しの1行を引く
    assert _rows(out / "summary.csv")[1][:2] == ["a.png", str(meta["count"])]
    assert f"{meta['count']} 個" in capsys.readouterr().out


def test_japanese_file_name_and_folder_input(tmp_path):
    folder = tmp_path / "写真"
    folder.mkdir()
    _save(folder / "硬貨1.png", make_sample(2)[0])
    (folder / "メモ.txt").write_text("画像ではない", encoding="utf-8")  # 画像でないものは無視する
    out = tmp_path / "結果"

    assert main([str(folder), "--out", str(out)]) == 0

    assert (out / "硬貨1.csv").exists()
    assert [r[0] for r in _rows(out / "summary.csv")[1:]] == ["硬貨1.png"]


def test_unreadable_image_is_skipped_and_exit_code_is_1(tmp_path, capsys):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    out = tmp_path / "out"

    assert main([str(bad), "--out", str(out)]) == 1  # 1枚も測れなかったら 1

    assert "[skip] 読めない画像" in capsys.readouterr().err
    assert _rows(out / "summary.csv") == [["画像", "個数", "mm/px"]]


def test_image_without_marker_is_skipped_but_others_still_measured(tmp_path, capsys):
    _save(tmp_path / "a_nomarker.png", np.full((400, 400, 3), 230, np.uint8))
    _save(tmp_path / "b_ok.png", make_sample(3)[0])
    out = tmp_path / "out"

    assert main([str(tmp_path), "--out", str(out)]) == 0  # 1枚でも測れたら 0

    assert "a_nomarker.png" in capsys.readouterr().err
    assert [r[0] for r in _rows(out / "summary.csv")[1:]] == ["b_ok.png"]
    assert not (out / "a_nomarker.csv").exists()
