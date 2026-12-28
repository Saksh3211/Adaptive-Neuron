# Simple adaptive-neuron models

The digit and text demos share [shared_model.py](./shared_model.py): both use
the project's `AdaptiveClassifier`, the same training/evaluation helpers, and
the same live loss/accuracy plot.

## Handwritten-digit image classifier

The digit model recognizes the offline scikit-learn 8×8 images of handwritten
numbers (digits 0–9). Each image becomes 64 pixel inputs. This is a small
supervised-learning demo, not evidence of broad AI capability.

From `ML\Research` in PowerShell:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python314\python.exe" .\simple_model\train_digits.py
```

It trains for 30 epochs by default. The live graph shows training and
validation cross-entropy and accuracy. Use `--epochs`, `--batch-size`,
`--learning-rate`, `--seed`, or `--no-live-plot` to change the run.

To classify one image, provide the trained checkpoint and an image containing
a single digit. The preprocessing converts it to grayscale, handles either
dark ink on white paper or light strokes on a dark background, and maps it to
the model's 8×8 input:

```powershell
python -m simple_model.predict_digit .\my_digit.png --model .\simple_model\runs\digits_YYYYMMDD_HHMMSS\model_state.pt
```

The output is one digit from 0 to 9 and the model's confidence. The classifier
was trained on scikit-learn's small 8×8 digit images; different handwriting,
photo quality, or image composition may reduce accuracy.

## Tiny text-reply model

[text_dataset.json](./text_dataset.json) holds example phrases, intent labels,
possible replies, and a fallback reply. The model learns to classify a phrase
as a greeting, a wellbeing question, thanks, or goodbye, then selects a
prewritten response for that category. It uses binary word-count
features; it does not generate original text or understand arbitrary
language. Early stopping uses the small validation split to avoid training
indefinitely on the tiny dataset. In chat, the model always replies with its
highest-scoring intent when the input contains any known vocabulary; the
confidence is shown but does not block a reply. It uses the fallback only
when every input word is unknown, so unrelated phrases that share known words
can still receive a wrong reply.

Run it from `ML\Research`:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python314\python.exe" .\simple_model\train_text.py
```

Training displays the same live loss/accuracy graph and then starts a
terminal chat. Try `hi` or `how are you`; type `quit` to exit. Use
`--no-chat` to stop after training, `--no-live-plot` to suppress the live
window, or `--epochs` to change the default 80 epochs.

## Saved run files

Each run creates a timestamped folder under `simple_model\runs` containing:

- `metrics.csv`: per-epoch training/validation loss, accuracy, and compute time.
- `training_progress.png`: saved loss and accuracy plots.
- `config.json`: task, data split, model, and runtime details.
- `summary.json`: held-out test metrics.
- `model_state.pt`: trained model weights.
- `text_model_config.json`: saved text vocabulary and reply mapping (text run only).

The text dataset is intentionally tiny and hand-written. Its validation/test
scores are only a basic code check, not proof of general text understanding.
