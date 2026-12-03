from pathlib import Path
from functools import partial
import tempfile
import unittest

import torch
from transformers import AutoModelForSequenceClassification, RobertaConfig, RobertaForSequenceClassification

from train_topdrop import prune_layers, validate_output_paths

remove_original_layers3_6 = partial(prune_layers, drop_layers=[3, 6])


def tiny_roberta(layers=12):
    return RobertaForSequenceClassification(RobertaConfig(
        vocab_size=20, hidden_size=16, intermediate_size=32,
        num_attention_heads=2, num_hidden_layers=layers, max_position_embeddings=64,
        hidden_dropout_prob=0, attention_probs_dropout_prob=0, num_labels=2,
        id2label={0: "False", 1: "True"}, label2id={"False": 0, "True": 1},
    ))


class DropLayers3And6Tests(unittest.TestCase):
    def test_removes_only_original_third_and_sixth_layers_and_preserves_remaining_weights(self):
        model = tiny_roberta()
        originals = list(model.roberta.encoder.layer)
        classifier = model.classifier
        metadata = remove_original_layers3_6(model)
        retained = list(model.roberta.encoder.layer)
        self.assertEqual(len(retained), 10)
        self.assertEqual(model.config.num_hidden_layers, 10)
        self.assertEqual(metadata["retained_original_layers_1based"], [1, 2, 4, 5, 7, 8, 9, 10, 11, 12])
        for new_index, source_index in enumerate([0, 1, 3, 4, 6, 7, 8, 9, 10, 11]):
            self.assertIs(retained[new_index], originals[source_index])
            self.assertEqual(retained[new_index].attention.self.layer_idx, new_index)
        self.assertIs(model.classifier, classifier)
        removed_parameters = sum(p.numel() for index in (2, 5) for p in originals[index].parameters())
        self.assertEqual(metadata["parameters_before"] - metadata["parameters_after"], removed_parameters)

    def test_saved_model_reloads_as_standard_roberta_with_identical_predictions(self):
        torch.manual_seed(42)
        model = tiny_roberta().eval()
        remove_original_layers3_6(model)
        inputs = dict(input_ids=torch.tensor([[0, 5, 6, 2], [0, 7, 8, 2]]),
                      attention_mask=torch.ones((2, 4), dtype=torch.long))
        with torch.inference_mode():
            before = model(**inputs, output_hidden_states=True)
        self.assertEqual(len(before.hidden_states), 11)  # embedding plus 10 layers
        with tempfile.TemporaryDirectory(prefix="drop-layer3-6-test-") as directory:
            model.save_pretrained(directory)
            restored = AutoModelForSequenceClassification.from_pretrained(directory, local_files_only=True).eval()
            self.assertEqual(restored.config.num_hidden_layers, 10)
            self.assertEqual(restored.config.layer_pruning["removed_original_layers_1based"], [3, 6])
            self.assertEqual(set(model.state_dict()), set(restored.state_dict()))
            with torch.inference_mode():
                after = restored(**inputs).logits
            torch.testing.assert_close(before.logits, after, rtol=0, atol=0)

    def test_refuses_already_shortened_model(self):
        model = tiny_roberta()
        remove_original_layers3_6(model)
        with self.assertRaisesRegex(ValueError, "12-layer"):
            remove_original_layers3_6(model)
        self.assertEqual(len(model.roberta.encoder.layer), 10)

    def test_refuses_non_roberta_model(self):
        model = tiny_roberta()
        model.config.model_type = "bert"
        with self.assertRaisesRegex(ValueError, "RoBERTa"):
            remove_original_layers3_6(model)

    def test_output_paths_preserve_source_existing_files_and_separation(self):
        with tempfile.TemporaryDirectory(prefix="drop-layer3-6-path-test-") as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            weight = source / "model.safetensors"
            weight.write_bytes(b"original weights")
            validate_output_paths(root / "new-model", root / "new-output", source)
            for model_dir, output_dir in ((source, root / "out"), (source / "nested", root / "out"),
                                          (root / "model", root / "model" / "checkpoints"),
                                          (root, root / "separate")):
                with self.assertRaises(ValueError):
                    validate_output_paths(model_dir, output_dir, source)
            self.assertEqual(weight.read_bytes(), b"original weights")


if __name__ == "__main__":
    unittest.main()
