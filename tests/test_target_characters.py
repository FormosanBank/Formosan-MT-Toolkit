from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import sentencepiece as spm
import torch
from setup_formosan_nllb200 import (
    count_sentences_with_unk,
    merge_sentencepiece,
    realign_embeddings,
    select_target_characters,
    train_auxiliary_spm,
)

BASE_TEXT = ["我你他 abc abd", "我你 bcd cd", '"ab" 他們'] * 30


def train_model(directory: Path, name: str, lines: list[str], **options) -> Path:
    source = directory / f"{name}.txt"
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(source),
        model_prefix=str(directory / name),
        character_coverage=1.0,
        hard_vocab_limit=False,
        minloglevel=2,
        pad_id=0,
        eos_id=1,
        unk_id=2,
        bos_id=-1,
        **options,
    )
    return directory / f"{name}.model"


class TargetCharacterSelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)
        base_path = train_model(
            self.path,
            "base",
            BASE_TEXT,
            vocab_size=40,
            model_type="bpe",
        )
        self.base = spm.SentencePieceProcessor(model_file=str(base_path))
        self.tokenizer = SimpleNamespace(sp_model=self.base)

    def merge(self, characters: list[str], aux_text: str = "tamu kaku") -> spm.SentencePieceProcessor:
        auxiliary = train_model(
            self.path,
            "aux",
            [aux_text] * 20,
            vocab_size=20,
            model_type="unigram",
            add_dummy_prefix=False,
        )
        merged = self.path / "merged.model"
        merge_sentencepiece(self.tokenizer, auxiliary, merged, characters)
        return spm.SentencePieceProcessor(model_file=str(merged))

    def test_selects_unknown_characters_above_the_threshold(self) -> None:
        texts = ["稻稻稻 我", "猴猴 妳", "我你 abc"]
        chosen = select_target_characters(texts, self.base, min_frequency=3)
        self.assertEqual(chosen, ["稻"])

    def test_known_characters_are_skipped(self) -> None:
        chosen = select_target_characters(["我你他 abc"] * 5, self.base, min_frequency=1)
        self.assertEqual(chosen, [])

    def test_characters_are_compared_after_normalization(self) -> None:
        # Full-width Latin letters normalize to known ASCII letters.
        chosen = select_target_characters(["ａｂｃ"] * 5, self.base, min_frequency=1)
        self.assertEqual(chosen, [])
        # Counts add up across forms that normalize to the same character.
        chosen = select_target_characters(["㈱", "㈱", "(株)"], self.base, min_frequency=3)
        self.assertIn("株", chosen)
        self.assertNotIn("㈱", chosen)

    def test_curly_quotes_are_selected(self) -> None:
        chosen = select_target_characters(["“a” ‘b"] * 3, self.base, min_frequency=3)
        self.assertEqual(chosen, ["‘", "“", "”"])

    def test_merged_model_encodes_new_characters_as_single_pieces(self) -> None:
        sp = self.merge(["稻", "“"])
        self.assertEqual(sp.encode("稻“", out_type=str)[-2:], ["稻", "“"])
        self.assertEqual(sp.decode(sp.encode("我稻你")), "我稻你")
        self.assertNotIn(sp.unk_id(), sp.encode("tamu abc"))

    def test_unk_sentence_counts_drop_after_merge(self) -> None:
        after = self.merge(["稻"])
        texts = ["稻 我", "我你", "稻稻"]
        self.assertEqual(count_sentences_with_unk(texts, self.base), 2)
        self.assertEqual(count_sentences_with_unk(texts, after), 0)

    def test_formosan_required_characters_stay_in_the_merged_model(self) -> None:
        text = self.path / "formosan.txt"
        text.write_text("ʉkʉ ʉmʉ\n" * 20, encoding="utf-8")
        output = self.path / "formosan.model"
        train_auxiliary_spm(text, output_model=output, vocab_size=12, required_chars="kmʉ")
        merged = self.path / "merged_formosan.model"
        merge_sentencepiece(self.tokenizer, output, merged, ["稻"])
        sp = spm.SentencePieceProcessor(model_file=str(merged))
        self.assertNotIn(sp.unk_id(), sp.encode("ʉkʉ"))
        self.assertNotIn(sp.unk_id(), sp.encode("稻"))


class FakeTokenizer:
    unk_token_id = 0

    def __init__(self, vocab, pieces=None):
        self.vocab = vocab
        self.pieces = pieces or {}

    def get_vocab(self):
        return self.vocab

    def __len__(self):
        return len(self.vocab)

    def __call__(self, text, **_kwargs):
        return {"input_ids": self.pieces.get(text, [0])}


class FakeModel:
    def __init__(self, weights):
        self.embedding = torch.nn.Embedding.from_pretrained(weights.clone())

    def get_input_embeddings(self):
        return self.embedding

    def resize_token_embeddings(self, size):
        previous = self.embedding.weight.detach().clone()
        self.embedding = torch.nn.Embedding(size, previous.shape[1])
        with torch.no_grad():
            self.embedding.weight[: len(previous)].copy_(previous)
        return self.embedding

    def tie_weights(self):
        return None


class TargetCharacterEmbeddingTests(unittest.TestCase):
    def test_new_characters_start_from_group_means_with_noise(self) -> None:
        weights = torch.tensor(
            [
                [0.0, 0.0],
                [1.0, 1.0],
                [10.0, 20.0],
                [14.0, 24.0],
                [100.0, -100.0],
                [5.0, 6.0],
            ]
        )
        old = FakeTokenizer(
            {"<unk>": 0, "eng_Latn": 1, "我": 2, "你": 3, "a": 4, '"': 5},
            {'"': [5]},
        )
        new_vocab = dict(old.vocab)
        new_vocab.update({"稻": 6, "猴": 7, "“": 8, "é": 9})
        new = FakeTokenizer(new_vocab)
        characters = ["稻", "猴", "“", "é"]

        model = FakeModel(weights)
        report = realign_embeddings(model, old, new, set(), target_characters=characters)
        rows = model.get_input_embeddings().weight.detach()
        cjk_mean = torch.tensor([12.0, 22.0])
        self.assertEqual(report["target_character_rows_initialized"], 4)
        self.assertTrue(torch.allclose(rows[6], cjk_mean, atol=0.5))
        self.assertTrue(torch.allclose(rows[7], cjk_mean, atol=0.5))
        self.assertFalse(torch.equal(rows[6], rows[7]))
        self.assertTrue(torch.equal(rows[8], weights[5]))
        self.assertFalse(torch.allclose(rows[9], cjk_mean, atol=1.0))

        again = FakeModel(weights)
        realign_embeddings(again, old, new, set(), target_characters=characters)
        self.assertTrue(torch.equal(rows, again.get_input_embeddings().weight.detach()))


if __name__ == "__main__":
    unittest.main()
