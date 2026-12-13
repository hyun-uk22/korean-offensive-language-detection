import csv
import json
from pathlib import Path
import tempfile
import unittest

from preprocessing.data_preprocessing_khaters import prepare_dataset


def make_source(root):
    rows = [{"text": f"문장 {index}\t인용 \"표현\"\n다음 줄", "label": label,
             "target_label": ["gender", "region_race"], "offensiveness_rationale": [[0, 2]],
             "target_rationale": []}
            for index, label in enumerate(("normal", "offensive", "L1_hate", "L2_hate"))]
    for split in ("train", "val", "test"):
        records = rows + ([{**rows[0], "text": " \t\n"}] if split == "train" else [])
        (root / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    return rows


class KHatersTests(unittest.TestCase):
    def test_conversion_preserves_text_order_labels_sources_and_official_splits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw, output = root / "raw", root / "converted"
            raw.mkdir()
            expected = make_source(raw)
            originals = {path: path.read_bytes() for path in raw.iterdir()}
            metadata = prepare_dataset(raw, output)
            self.assertIsNone(metadata["split_seed"])
            self.assertEqual(metadata["split_strategy"], "official_splits_preserved")
            for split in ("train", "validation", "test"):
                with (output / f"{split}.tsv").open(encoding="utf-8", newline="") as handle:
                    actual = list(csv.DictReader(handle, delimiter="\t"))
                source_rows = expected + ([{**expected[0], "text": " \t\n"}] if split == "train" else [])
                self.assertEqual(len(actual), len(source_rows))
                self.assertEqual({row["hate"] for row in actual}, {"normal", "offensive", "L1_hate", "L2_hate"})
                for before, after in zip(source_rows, actual):
                    self.assertEqual(after["comments"], before["text"])
                    self.assertEqual(after["hate"], before["label"])
                    for field in ("target_label", "offensiveness_rationale", "target_rationale"):
                        self.assertEqual(json.loads(after[field]), before[field])
            self.assertEqual(metadata["splits"]["train"]["retained_empty_text_lines"], [5])
            self.assertEqual(metadata["splits"]["train"]["excluded_rows"], [])
            self.assertEqual(prepare_dataset(raw, output), metadata)
            for path, content in originals.items():
                self.assertEqual(path.read_bytes(), content)

    def test_invalid_source_does_not_write_partial_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            raw = Path(temporary) / "raw"
            raw.mkdir()
            make_source(raw)
            (raw / "test.jsonl").write_text(json.dumps({"text": "문장", "label": "unknown"}), encoding="utf-8")
            output = Path(temporary) / "converted"
            with self.assertRaises(ValueError):
                prepare_dataset(raw, output)
            self.assertFalse(output.exists())

    def test_existing_outputs_and_raw_files_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            raw = Path(temporary) / "raw"
            raw.mkdir()
            make_source(raw)
            output = Path(temporary) / "converted"
            path = output / "train.tsv"
            path.parent.mkdir(parents=True)
            path.write_text("existing experiment", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                prepare_dataset(raw, output)
            self.assertEqual(path.read_text(encoding="utf-8"), "existing experiment")
            self.assertFalse((output / "validation.tsv").exists())
            with self.assertRaises(ValueError):
                prepare_dataset(raw, raw)


if __name__ == "__main__":
    unittest.main()
