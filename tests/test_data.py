import pandas as pd
import pytest

from tagger.config import HOLDOUT_CSV, TRAIN_CSV
from tagger.data import clean_text, load, validate


def test_clean_text():
    assert clean_text("Hello, WORLD! https://x.com/a C++") == "hello world c++"


def test_validate_rejects_unknown_tag():
    with pytest.raises(ValueError, match="Unknown tags"):
        validate(pd.DataFrame({"title": ["a"], "description": ["b"], "tag": ["cooking"]}))


def test_no_exam_rows_in_training_data():
    assert not set(load(TRAIN_CSV)[0]) & set(load(HOLDOUT_CSV)[0])
