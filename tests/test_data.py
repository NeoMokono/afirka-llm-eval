from eval.data import read_jsonl, read_tsv


def test_read_tsv_preserves_quotes_and_embedded_newlines_exactly(tmp_path):
    f = tmp_path / "x.tsv"
    f.write_bytes(b'q\ta\n"line1\r\nline2 ""quoted"""\tB\nplain\tC\n')
    rows = read_tsv(f)
    assert len(rows) == 2                                 # rows, not lines
    assert rows[0]["q"] == 'line1\r\nline2 "quoted"'       # data is not rewritten (no newline translation)
    assert rows[0]["a"] == "B" and rows[1]["q"] == "plain"


def test_read_jsonl_skips_blank_lines(tmp_path):
    f = tmp_path / "x.jsonl"
    f.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
    assert [r["a"] for r in read_jsonl(f)] == [1, 2]
