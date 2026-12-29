"""Behaviour tests: does the model act sensibly, whatever its average score?"""
import pytest

from tagger.predict import predict


@pytest.mark.parametrize("title, description, tag", [
    ("Image segmentation with U-Net", "Detect objects in images with a CNN.", "computer-vision"),
    ("Fine-tuning BERT", "Text classification with transformers language models.",
     "natural-language-processing"),
    ("ML pipelines in production", "Deploy, version and monitor machine learning models.", "mlops"),
])
def test_obvious_cases(title, description, tag):
    assert predict(title, description)["tag"] == tag


def test_capitals_and_punctuation_do_not_matter():
    assert predict("Object Detection!!!", "YOLO.") == predict("object detection", "yolo")


def test_nonsense_goes_to_review():
    assert predict("zzqx", "")["needs_review"]
