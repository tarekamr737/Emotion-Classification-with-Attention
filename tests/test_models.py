import torch

from emotion_classifier.models import SequenceModelConfig, create_sequence_model


def test_all_custom_models_return_six_class_logits() -> None:
    ids = torch.tensor([[2, 3, 4, 0], [5, 6, 0, 0]], dtype=torch.long)
    mask = ids.ne(0)
    for name in ("lstm", "gru", "bilstm_attention"):
        model = create_sequence_model(
            SequenceModelConfig(model_name=name, vocabulary_size=16, embedding_dim=8, hidden_dim=4)
        )
        output = model(ids, mask)
        assert output["logits"].shape == (2, 6)


def test_attention_excludes_padding_and_aligns_to_sequence() -> None:
    ids = torch.tensor([[2, 3, 4, 0, 0]], dtype=torch.long)
    mask = ids.ne(0)
    model = create_sequence_model(
        SequenceModelConfig(
            model_name="bilstm_attention", vocabulary_size=16, embedding_dim=8, hidden_dim=4
        )
    )
    weights = model(ids, mask)["attention_weights"]
    assert weights.shape == ids.shape
    assert torch.allclose(weights[0, 3:], torch.zeros(2), atol=1e-7)
    assert torch.allclose(weights.sum(dim=1), torch.ones(1), atol=1e-6)
