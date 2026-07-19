from emotion_classifier.vocabulary import PAD_TOKEN, UNK_TOKEN, build_vocabulary


def test_vocabulary_uses_training_text_and_fixed_padding() -> None:
    vocabulary = build_vocabulary(["Joy joy!", "Sadness?"], min_frequency=1)
    ids, mask, tokens = vocabulary.encode_text("Joy unknown!", max_length=5)
    assert tokens == ["joy", "unknown", "!"]
    assert ids[0] == vocabulary.token_to_id["joy"]
    assert ids[1] == vocabulary.unk_id
    assert ids[3:] == [vocabulary.pad_id, vocabulary.pad_id]
    assert mask == [1, 1, 1, 0, 0]
    assert vocabulary.token_to_id[PAD_TOKEN] == 0
    assert vocabulary.token_to_id[UNK_TOKEN] == 1
