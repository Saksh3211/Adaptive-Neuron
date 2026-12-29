# Small LLM (Google Colab)

This project trains a small decoder-only Transformer from randomly initialized
weights. It learns next-token prediction from text; it is not pretrained,
instruction-tuned, or guaranteed to answer questions like a chat assistant.
The default model is about 14 million parameters, with a 512-token context.

## Run in Google Colab

Choose a GPU runtime in **Runtime > Change runtime type**. A Colab T4 is a
reasonable starting point; CPU training is supported but much slower.

```python
!git clone https://github.com/Saksh3211/Adaptive-Neuron.git
%cd /content/Adaptive-Neuron/Small_LLM
!pip install -r requirements.txt
```

Mount Google Drive so the downloaded corpus and checkpoints survive a runtime
reset:

```python
from google.colab import drive
drive.mount("/content/drive")
```

Train with the default 2 GiB of UTF-8 text and 5,000 optimization steps:

```python
!python train.py \
  --data-dir /content/drive/MyDrive/small_llm/data \
  --cache-dir /content/small_llm_cache \
  --output-dir /content/drive/MyDrive/small_llm/runs \
  --target-text-gib 2 \
  --max-steps 5000
```

The first run streams FineWeb-Edu's `sample-10BT` configuration and writes
training and validation JSONL files to `--data-dir`. “2 GiB” is the approximate
sum of the text fields, not a cap on network traffic: the dataset client may
download larger parquet shards. Tokenized files go in a dataset- and
tokenizer-specific subdirectory of `--cache-dir`, shared by runs with the same
dataset path and tokenizer settings. Tokenization uses batches and prints
progress as it works.
After an interruption, rerun the same command with the same `--data-dir` and
`--cache-dir` to continue from the last saved batch instead of starting over.
The `/content` cache survives a stopped cell while the runtime remains alive;
it is cleared if the Colab runtime is reset. Set `--cache-dir` to a Drive path
if you need the tokenization cache to survive a runtime reset, noting that Drive
I/O can be slower.

Run the command in a Colab code cell. To stop it, use the cell's stop button;
after it stops, rerun that same cell to resume preprocessing. Avoid typing
navigation keys into a running shell.

The default model uses six Transformer blocks, width 384, six attention heads,
and a byte-level BPE tokenizer. The default 5,000 steps process about 41 million
training token positions (16 sequences × 512 tokens per step); this is a small
starter run, not a claim that every downloaded token has been trained on.
Increase `--max-steps` if you want a longer run. Training prints train and
validation cross-entropy periodically and appends them to `metrics.csv`.

## Resume training

Checkpoints are saved every 250 steps. After mounting the same Drive, resume
from the run's `last.pt` checkpoint. To continue an existing run without
changing its learning-rate schedule, keep its configured total step count. To
start a new 20,000-step cosine-decay phase after a 20,000-step run:

```python
!python train.py \
  --resume /content/Adaptive-Neuron/Small_LLM/checkpoints/run_YYYYMMDD_HHMMSS/last.pt \
  --max-steps 40000 \
  --continuation-steps 20000 \
  --continuation-min-learning-rate 1e-5
```

The continuation starts at the learning rate the original schedule reached at
the checkpoint (3e-5 at step 20,000 with the defaults), then smoothly cosine
decays to 1e-5 at step 40,000. Its schedule is saved in `config.json`. If
interrupted during this phase, resume from `last.pt` with `--max-steps 40000`;
the saved continuation schedule is reused. Keep the corpus directory and
tokenized cache from the saved configuration available.

## Generate text

Use the `best.pt` checkpoint path printed by training:

```python
!python generate.py \
  --checkpoint /content/drive/MyDrive/small_llm/runs/run_YYYYMMDD_HHMMSS/best.pt \
  --prompt "The future of artificial intelligence" \
  --max-new-tokens 160
```

Generation supports `--temperature`, `--top-k`, and `--device auto|cuda|cpu`.
The model may produce repetitive, incoherent, or factually incorrect output,
especially after a short training run.

## Data and files

The downloader uses the Hugging Face dataset
[`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu),
configuration `sample-10BT`. The dataset card reports ODC-BY metadata. The
underlying pages come from web crawls and may have their own rights and terms;
review the dataset card and applicable terms before training or sharing
artifacts. The scripts record the dataset source and license metadata in
`manifest.json`.

Downloaded data, tokenized files, and checkpoints are ignored by Git. Do not
commit the corpus or model checkpoints to the repository.

### Local smoke run

Create a `data/fineweb_edu/train.jsonl` and `validation.jsonl` containing
newline-delimited JSON objects with a `text` field, then use a short run:

```powershell
python train.py --data-dir data/fineweb_edu --output-dir checkpoints `
  --vocab-size 512 --block-size 64 --n-layer 2 --n-head 4 --n-embd 128 `
  --batch-size 2 --warmup-steps 2 --max-steps 4 `
  --eval-interval 2 --eval-batches 1 --checkpoint-interval 2
```

The smoke dataset must contain enough text to produce at least 66 tokens in
each split for that block size.
