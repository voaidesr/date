import csv
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import saroco
from experiments.create_masks import generate
from experiments.saroco import evaluation_data, metrics
from simpletransformers.language_modeling import LanguageModelingModel
from simpletransformers.language_modeling.language_modeling_utils import (
    DocumentDataset, eligible_tokens, length_patterns, mask_tokens, rmd_loss,
)


class SaRoCoTests(unittest.TestCase):
    def test_splits_and_contamination(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(saroco, "ROOT", Path(folder)):
            for split in ("train", "validation", "test"):
                with (Path(folder) / f"{split}.csv").open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["index", "title", "content", "label"])
                    for i in range(200):
                        writer.writerow([i, "", f"{split} Și $NE$, a!\nDa.", int(i >= 100)])
            train, missing = saroco.load_split("train", "bodies")
            self.assertEqual(missing, {0: 0, 1: 0})
            self.assertEqual(train[0][0][1], "train Și $NE$, a!\nDa.")
            self.assertEqual(saroco.load_split("validation", "bodies")[0][0][0][1],
                             "validation Și $NE$, a!\nDa.")
            self.assertEqual(saroco.load_split("test", "bodies")[0][0][0][1],
                             "test Și $NE$, a!\nDa.")
            self.assertEqual(saroco.training_rows(train, 0, 42), train[0])
            for ratio in (5, 10, 15):
                rows = saroco.training_rows(train, ratio, 42)
                self.assertEqual(rows, saroco.training_rows(train, ratio, 42))
                self.assertEqual(rows[:100], train[0])
                self.assertTrue(set(rows[100:]) <= set(train[1]))
                self.assertAlmostEqual((len(rows) - 100) / len(rows), ratio / 100, delta=0.005)
            with self.assertRaisesRegex(ValueError, "No regular training"):
                saroco.training_rows(saroco.load_split("train", "headlines")[0], 0, 42)

    def test_orientation(self):
        summary, _ = metrics([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
        self.assertEqual(summary, {"auroc": 1, "auprc": 1})
        self.assertEqual(metrics([0, 1], [0.8, 0.2])[0]["auroc"], 0)

    def test_pattern_cardinality(self):
        for length in (1, 2, 3, 5, 8, 9, 126, 510):
            patterns = length_patterns(length, 50, 0.5, 42)
            self.assertEqual(len(set(label for label, _ in patterns)), len(patterns))
            self.assertEqual(len(set(bits for _, bits in patterns)), len(patterns))
            self.assertTrue(all(len(bits) == (length + 1) // 2 for _, bits in patterns))
            if length >= 8:
                self.assertEqual(len(patterns), 50)
        self.assertEqual(len(length_patterns(2, 50, 0.5, 42)), 2)
        self.assertEqual(len(length_patterns(1, 50, 0.5, 42)), 1)


class DateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        vocab = ["Și", "a", "[SEP]", "în", "!", "[PAD]", "[UNK]", "[MASK]", "NE",
                 "$", "[CLS]", "Da", "ei", "nu", "sunt", "A"]
        Path(temp.name, "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
        cls.masks = generate(8, 50, 0.5, random.Random(42))
        config = dict(embedding_size=8, hidden_size=8, num_attention_heads=2,
                      intermediate_size=16, num_hidden_layers=1)
        args = dict(tokenizer_name=temp.name, do_lower_case=False, max_seq_length=10,
                    block_size=10, manual_seed=42, random_generator=1, silent=True,
                    token_weighted=True, generator_config=config, discriminator_config=config)
        cls.date = LanguageModelingModel("electra", None, masks=cls.masks, args=args, use_cuda=False)
        cls.tokenizer = cls.date.tokenizer
        cls.model = cls.date.model.eval()

    def test_vocabulary_and_case(self):
        self.assertEqual(self.tokenizer.tokenize("Și în $NE$ a!"), ["Și", "în", "$", "NE", "$", "a", "!"])
        self.assertEqual(self.tokenizer.pad_token_id, 5)
        for config in (self.date.config, self.date.generator_config, self.date.discriminator_config):
            self.assertEqual(config.vocab_size, len(self.tokenizer))
            self.assertEqual(config.pad_token_id, 5)
        self.assertEqual(set(self.model.replacement_ids.tolist()),
                         set(range(len(self.tokenizer))) - set(self.tokenizer.all_special_ids))

    def test_corruption(self):
        batch = torch.tensor([[10, 0, 1, 3, 4, 8, 9, 11, 12, 2],
                              [10, 0, 6, 3, 7, 2, 5, 5, 5, 5],
                              [10, 1, 2, 5, 5, 5, 5, 5, 5, 5]])
        eligible = eligible_tokens(batch, self.tokenizer.all_special_ids)
        for mode in ("fixed", "corrected"):
            inputs, labels, classes = mask_tokens(batch, self.tokenizer, self.masks,
                                                  SimpleNamespace(masking=mode))
            self.assertTrue(torch.equal(inputs[~eligible], batch[~eligible]))
            self.assertTrue((labels[~eligible] == -100).all())
            if mode == "corrected":
                self.assertEqual(labels.ne(-100).sum(1).tolist(), [4, 1, 1])
                self.assertEqual(classes[-1].item(), -100)
                self.assertEqual(rmd_loss(torch.zeros(1, 50), classes[-1]).item(), 0)
                pattern = self.masks[classes[0].item()]["mask"]
                self.assertEqual(labels[0, 1:-1].ne(-100).tolist(), pattern)
        inputs, labels, _ = mask_tokens(batch, self.tokenizer, self.masks, self.date.args, no_mask=True)
        self.assertTrue(torch.equal(inputs, batch))
        self.assertTrue((labels == -100).all())

    def test_rtd_collision_and_padding(self):
        short = torch.tensor([[10, 0, 1, 6, 2]])
        long = torch.cat((short, torch.full((1, 123), 5)), 1)
        predictions = []
        for batch in (short, long):
            labels = torch.full_like(batch, -100)
            labels[0, 1:3] = batch[0, 1:3]
            inputs = batch.masked_fill(labels != -100, 7)
            # Sample ID 0 twice. The first draw matches the original.
            with patch("torch.randint", return_value=torch.zeros(2, dtype=torch.long)):
                out = self.model(inputs, labels, attention_mask=batch.ne(5))
            self.assertEqual(out[6][0, :5].tolist(), [0, 0, 1, 0, 0])
            self.assertEqual(out[3][0, :5].tolist(), [10, 0, 0, 6, 2])
            expected = torch.nn.functional.binary_cross_entropy_with_logits(
                out[8][0, 1:3], torch.tensor([0., 1.]))
            torch.testing.assert_close(out[4], expected)
            predictions.append((out[2], out[4], out[8][:, :5]))
        torch.testing.assert_close(*predictions, atol=1e-6, rtol=1e-5)

    def test_learned_generator_excludes_specials_and_padding(self):
        batch = torch.tensor([[10, 0, 1, 2, 5, 5, 5]])
        inputs = batch.clone()
        inputs[0, 1:3] = 7
        labels = batch.masked_fill(inputs == batch, -100)
        with patch.object(self.model, "random_generator", False):
            with patch.object(self.model.generator_model, "forward",
                              wraps=self.model.generator_model.forward) as forward:
                out = self.model(inputs, labels, attention_mask=batch.ne(5))
                self.assertTrue(torch.equal(forward.call_args.kwargs["attention_mask"], batch.ne(5)))
        expected = torch.nn.functional.cross_entropy(out[1][0, 1:3], batch[0, 1:3])
        torch.testing.assert_close(out[0], expected)
        self.assertTrue(set(out[3][0, 1:3].tolist()).isdisjoint(self.tokenizer.all_special_ids))
        self.assertTrue(torch.equal(out[3][inputs == batch], batch[inputs == batch]))

    def test_attention_and_scoring(self):
        batch = torch.tensor([[10, 0, 1, 2] + [5] * 124])
        attention = self.model.discriminator_model.electra(
            batch, attention_mask=batch.ne(5), output_attentions=True)[-1][0]
        self.assertEqual(attention[..., 4:].count_nonzero().item(), 0)
        self.assertTrue((attention[:, :, 0, 0] > 0).all())
        before = [p["mask"].copy() for p in self.masks]
        short = self.date.test_anomaly(batch[:, :4])[3]
        long = self.date.test_anomaly(batch)[3]
        np.testing.assert_allclose(short, long, atol=1e-6)
        self.assertEqual(np.isfinite(self.date.current_batch_scores_pl).sum(), 2)
        self.assertEqual(before, [p["mask"] for p in self.masks])

    def test_document_aggregation(self):
        args = SimpleNamespace(max_seq_length=10, stride=0.8)
        dataset = DocumentDataset(self.tokenizer, args, ["Și a " * 5, "a !"])
        self.assertEqual(dataset.idx_l, [2])
        scores = self.date.calculate_scores(DataLoader(dataset, batch_size=1), "test")[3]
        self.assertEqual(len(scores), 2)
        for score, tokens, count in zip(scores, self.date.current_scores_pl, (10, 2)):
            self.assertEqual(np.isfinite(tokens).sum(), count)
            self.assertAlmostEqual(score, np.nanmean(tokens))

    def test_excluded_rows_keep_original_ids(self):
        groups = {0: [(8, "Și"), (9, "[UNK]"), (10, "Da")], 1: [(2, "a!")]}
        with patch.object(self.date.args, "skip_empty_documents", True, create=True):
            datasets, retained, skipped = evaluation_data(self.date, groups)
        self.assertEqual(skipped, {0: [9], 1: []})
        self.assertEqual([row[0] for row in retained[0]], [8, 10])
        self.assertEqual(datasets[0].idx_l, [1])


if __name__ == "__main__":
    unittest.main()
