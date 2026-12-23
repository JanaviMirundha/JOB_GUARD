import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from stage2.train import choose_threshold, evaluate, load_split, predict_scores


class FakeTokenizer:
    def __call__(self, texts, **kwargs):
        token_ids = [2 if "warning" in text else -1 for text in texts]
        values = torch.tensor([[token] for token in token_ids], dtype=torch.long)
        return {"input_ids": values, "attention_mask": torch.ones_like(values)}


class FakeModel:
    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask):
        scores = input_ids[:, 0].to(torch.float32)
        return SimpleNamespace(
            logits=torch.stack((torch.zeros_like(scores), scores), dim=1)
        )


def test_distilbert_prediction_helper_tokenizes_and_returns_fake_scores():
    scores, seconds_per_example = predict_scores(
        FakeModel(),
        FakeTokenizer(),
        ["warning payment", "ordinary job"],
        torch.device("cpu"),
        batch_size=2,
    )

    assert scores.shape == (2,)
    assert scores[0] > scores[1]
    assert seconds_per_example >= 0


def test_distilbert_threshold_and_confusion_matrix_use_fake_class():
    labels = np.array([0, 1, 1, 0])
    scores = np.array([0.1, 0.6, 0.4, 0.3])

    threshold = choose_threshold(labels, scores)
    metrics = evaluate(labels, scores, threshold)

    assert threshold == 0.4
    assert metrics["confusion_matrix_labels_0_1"] == [[2, 0], [0, 2]]


def test_split_reader_checks_label_values(tmp_path):
    path = tmp_path / "invalid.csv.gz"
    pd.DataFrame(
        {"combined_text": ["job"], "fraudulent": ["unknown"]}
    ).to_csv(path, index=False, compression="gzip")

    with pytest.raises(ValueError, match="invalid fraudulent labels"):
        load_split(path)


def test_cuda_training_request_fails_before_download_on_cpu_only_machine():
    if torch.cuda.is_available():
        pytest.skip("This test is specifically for the observed CPU-only environment.")
    from stage2.train import train

    with pytest.raises(RuntimeError, match="no CUDA-enabled"):
        train(device_name="cuda")


def test_stage2_metadata_validation_fails_for_untrained_model(tmp_path):
    from stage2.inference import DistilBERTClassifier

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "jobguard_metadata.json").write_text(
        json.dumps({"threshold": 1.5}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="threshold"):
        DistilBERTClassifier(tmp_path)


def test_distilbert_model_loads_and_predicts_without_downloading_weights(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (
        DistilBertConfig,
        DistilBertForSequenceClassification,
        PreTrainedTokenizerFast,
    )

    vocabulary = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "[MASK]": 4,
        "warning": 5,
        "job": 6,
    }
    tokenizer_backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer_backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    tokenizer.save_pretrained(tmp_path)
    model = DistilBertForSequenceClassification(
        DistilBertConfig(
            vocab_size=len(vocabulary),
            max_position_embeddings=32,
            dim=16,
            hidden_dim=32,
            n_layers=1,
            n_heads=2,
            num_labels=2,
        )
    )
    model.save_pretrained(tmp_path)
    (tmp_path / "jobguard_metadata.json").write_text(
        json.dumps({"threshold": 0.53, "max_length": 16}), encoding="utf-8"
    )

    from stage2.inference import DistilBERTClassifier

    classifier = DistilBERTClassifier(tmp_path, device_name="cpu")
    probabilities = classifier.predict_proba(["warning job", "job"])

    assert probabilities.shape == (2, 2)
    assert np.all(np.isfinite(probabilities))
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
