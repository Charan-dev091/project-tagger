# Project tagger

Reads the title and description of a machine learning project and tags it `computer-vision`, `natural-language-processing`, `mlops` or `other`. The point is not only the model but the system around it: data checks, experiment tracking, a quality gate, tests, an API and automatic checks on GitHub.

## Results on 191 unseen projects

| Measure | Result |
|---|---|
| Accuracy | 91.6% |
| Macro F1 (every tag counts equally) | 0.905 |
| Accuracy when confident (181 projects) | 93.9% |
| Accuracy on those sent to a human (10 projects) | 50% |

Weakest tag: `mlops`, F1 0.84, which has the fewest examples.

## How it fits together

```text
data/*.csv -> data.py (check, clean) -> train.py (compare, track, quality gate)
                                            |
                        evaluate.py <- saved model -> predict.py -> serve.py (API)
```

## Run it

Needs Python 3.11 or newer. Run everything from this folder.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m tagger.train           # compare models, save the best
python -m tagger.evaluate        # final exam
python -m pytest                 # tests
uvicorn tagger.serve:app         # then open http://localhost:8000/docs
```

See every experiment: `mlflow ui --backend-store-uri sqlite:///mlflow.db`, then open http://localhost:5000

With Docker, after training: `docker build -t project-tagger .` then `docker run -p 8000:8000 project-tagger`

## Learn it, in reading order

1. **`tagger/data.py`**: a model can only be as good as its data, so training stops if a column is missing, a row is repeated or a tag is unknown.
2. **`tagger/train.py`**: models need numbers, so **TF-IDF** turns text into them. A word scores high if it is common in this text but rare in others. The winner also uses pieces of words, so "segmenting" and "segmentation" look related.
3. **MLflow** (inside `train.py`): records the settings and score of every experiment.
4. **The quality gate** (end of `train.py`): a model below the minimum score is never saved.
5. **`tagger/evaluate.py`**: one average can hide problems, so it also scores each tag and different groups of projects.
6. **`tagger/predict.py`**: when the model is unsure it sets `needs_review`, so a person can check.
7. **`tagger/serve.py`**: the API. It rejects bad input and logs each result's confidence. A falling average is an early warning.
8. **`tests/`**: three kinds, for data, model behaviour and the API.
9. **`.github/workflows/ci.yml`**: retrains and tests on every push. It only runs if this folder is the top level of its own repo.

## Limits

- Only 764 training examples, all from 2020, so newer jargon may confuse it.
- A confident score is not a guarantee: about 6% of confident answers in the exam were wrong.

## Next challenge

Fine-tune a small language model such as DistilBERT on the same data, using a free Colab GPU. Compare it with this one on macro F1, speed and size. Is it worth the extra cost?

## Credit

Data and idea from [Made With ML](https://github.com/GokuMohandas/Made-With-ML) by Goku Mohandas, MIT license (`data/LICENSE`). The code here is a smaller system written separately.
