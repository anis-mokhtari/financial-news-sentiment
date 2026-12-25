# Financial News Sentiment Classification

Classifying sentences from financial news as **positive**, **neutral** or **negative**, and comparing a classical NLP baseline with a fine-tuned transformer.

**Demo:** [huggingface.co/spaces/Anis30/financial-news-sentiment](https://huggingface.co/spaces/Anis30/financial-news-sentiment) (both models run in your browser)

![Demo](figures/demo.png)

## Results

Same 484 test sentences for every model:

| Model | Macro-F1 | Accuracy |
|---|---|---|
| Always answer "neutral" | 0.248 | 0.593 |
| TF-IDF + logistic regression | 0.717 | 0.773 |
| **Fine-tuned FinBERT** (mean of 3 seeds) | **0.836 ± 0.012** | **0.855** |

- The seed kept for deployment was chosen on the validation set, not on the test set. It scores 0.825 on the test set, the lowest of the three seeds (0.848, 0.825, 0.834).
- For that model, the gain over the baseline is +0.108 macro-F1, with a 95% paired bootstrap interval of [0.060, 0.157].

![F1 per class](figures/f1_per_class.png)

The largest gain is on the **negative** class, the rarest one (12% of the data): F1 goes from 0.62 to 0.81.

## What the errors show

**1. Human disagreement limits the score.** Each sentence was labelled by several annotators. When they all agreed, FinBERT is right 97% of the time. When only 50 to 66% agreed, it falls to 58%, no better than the baseline.

| Annotators who agreed | Sentences | Baseline accuracy | FinBERT accuracy |
|---|---|---|---|
| 100% | 229 | 0.856 | 0.969 |
| 75 to 99% | 124 | 0.766 | 0.847 |
| 66 to 75% | 74 | 0.662 | 0.689 |
| 50 to 66% | 57 | 0.597 | 0.579 |

**2. Fewer serious mistakes.** Confusing positive with negative is the worst error. It happens 20 times with the baseline and 10 times with FinBERT.

**3. FinBERT still struggles to compare numbers.** It calls "Operating profit margin was 8.3 % , compared to 11.8 % a year earlier" positive. No word says that the margin fell: the model has to compare 8.3 and 11.8.

**4. It is overconfident.** 46 of its 73 errors have a probability above 0.9, so the probabilities should be calibrated before being used as a confidence score.

![Confusion matrices](figures/confusion_matrices.png)

## Method

**Data.** [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) (Malo et al., 2014), the version where at least 50% of annotators agree: 4,846 sentences, 4,836 after removing duplicates and contradictory labels. Split 80 / 10 / 10, stratified by class. Sentences that differ only by their numbers stay in the same part.

**Baseline.** TF-IDF on words and word pairs + logistic regression. Hyperparameters chosen by 5-fold cross-validation on the training set.

**Transformer.** [`yiyanghkust/finbert-pretrain`](https://huggingface.co/yiyanghkust/finbert-pretrain), a BERT pre-trained on company filings, earnings calls and analyst reports, fine-tuned with a plain PyTorch loop (AdamW, learning rate 2e-5, batch size 16, 4 epochs with the best one kept on validation).

**Avoiding data leakage.** The best-known FinBERT, `ProsusAI/finbert`, was already fine-tuned on Financial PhraseBank. Evaluating it here would mean testing it on sentences it may have seen in training, so it is not used.

**Deployment.** The model is exported to ONNX and quantized (4-bit matrices, 8-bit embeddings):

| | Size | Macro-F1 | Median time per sentence (2 CPU cores) |
|---|---|---|---|
| ONNX, 32 bits | 439 MB | 0.825 | 57 ms |
| ONNX, quantized | 80 MB | 0.817 | 46 ms |

## Run it

Use the trained model through the API:

```bash
docker build -t sentiment-api .
docker run -p 8000:8000 sentiment-api

curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"sentences": ["Operating profit rose to EUR 13.1 mn from EUR 8.7 mn."]}'
```

An interactive test page is available at `http://localhost:8000/docs`.

Reproduce everything (about 80 minutes on 2 CPU cores, measured; the script also uses an NVIDIA GPU or an Apple Silicon Mac if it finds one, not tested):

```bash
pip install -r requirements.txt
./run_all.sh            # data, baseline, 4 fine-tuning runs, comparison
python src/export.py    # ONNX export and quantization
pytest                  # tests
```

## Repository

| Path | Role |
|---|---|
| `src/data.py` | Download, clean, split |
| `src/baseline.py` | TF-IDF + logistic regression |
| `src/finetune.py` | FinBERT fine-tuning |
| `src/evaluate.py` | Comparison, error analysis, figures |
| `src/export.py` | ONNX export and quantization |
| `api/main.py`, `Dockerfile` | FastAPI service |
| `space/` | Browser demo |
| `results/` | Scores and test predictions |

The trained model is stored on the `model-weights` branch.

## Limits

- Small test set: only 60 negative sentences, hence the confidence interval.
- One source of data, with many sentences about Finnish companies, mostly from 2005 to 2010. Performance on tweets or other markets is unknown.
- Sentiment of a sentence is not a trading signal. No link with stock prices was tested.

## License

The code is under the MIT license. Financial PhraseBank is under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/): the trained models, the example sentences in `results/` and the demo are for **non-commercial use only**.

> Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). Good debt or bad debt: Detecting semantic orientations in economic texts. *Journal of the Association for Information Science and Technology*, 65(4), 782-796.
