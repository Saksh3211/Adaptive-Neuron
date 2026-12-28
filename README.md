# Adaptive Logical Neuron experiments

## Project map

- `adaptive_neuron.py`: neuron and network architecture definitions.
- `learning_rate_policy.py`: the constant and loss-based learning-rate rules.
- `experiment_utils.py`: shared parameter counting, matched-MLP sizing, and CSV output.
- `experiments/`: runnable demos and controlled benchmark scripts.
- `tests/`: checks for model behavior, experiment utilities, and digit-image preprocessing.
- `simple_model/`: small digit-image and text-intent demos; see its README for commands.
- `Small_LLM/`: a from-scratch text model with Google Colab download, training,
  resume, and generation instructions.

From the repository root, run `Set-Location .\ML\Research` first. The module
commands below assume that working directory.

The current experiment has a configurable bank of parallel adaptive neurons.
Every neuron receives the original input; neurons do not consume one another's
outputs. Each neuron combines linear, quadratic, and `tanh` branches using its
own input-dependent softmax gate. A separate sigmoid significance gate scales
each neuron's output.

The significance penalty is an L1 penalty on each neuron's absolute output
contribution. A neuron's significance is its share of the sum of mean absolute
contributions on validation inputs. After a warm-up period, neurons below the
pruning threshold are considered for disconnection one at a time. A proposed
disconnection is retained only if it increases validation MSE by no more than
the configured tolerance (5% by default), and at least one neuron stays
active. Disconnected parameters remain in the saved model state, so this is
connectivity pruning rather than physical model compression.

## Architecture variants

| Model | Structure | Purpose |
| --- | --- | --- |
| `AdaptiveLogicalNeuron` | One neuron with linear, quadratic, and `tanh` branches plus an input-dependent softmax gate. | Simplest adaptive unit. |
| `WideAdaptiveNetwork` | Independent neurons all read the original input; their outputs are significance-gated and summed. | Tests parallel operations and safe pruning without peer-to-peer connections. |
| `StackedAdaptiveNetwork` | A hidden layer of independent adaptive neurons feeds one adaptive output neuron. | A deeper, more expressive alternative with connections only between layers. |
| `AdaptiveClassifier` | Independent adaptive neurons produce class logits. | Tests the operation mixture on classification and token prediction. |
| `ConventionalMLP` | One-hidden-layer `tanh` MLP. | Standard baseline in `experiments/compare_architectures.py`; its hidden width is selected to closely match each adaptive model's parameter count. |

These are candidates for comparison, not established improvements over standard
networks. A model is only a better alternative if controlled experiments
demonstrate a repeatable advantage.

## Staged comparison and learning-rate study

The experiments are organized in three levels:

1. **Basic:** one `AdaptiveLogicalNeuron` versus a parameter-matched MLP on
   \(x^2\).
2. **Current:** parallel and stacked adaptive networks versus matched MLPs on
   \(xy+\sin(x)\).
3. **Advanced:** 8×8 digit classification and a generated four-symbol
   next-token rule, each compared with a matched MLP.

Compare a constant learning rate \(c\) with the requested
\(\lvert\text{loss}/4\rvert\) rule using:

```powershell
python -m experiments.learning_rate_study --live-plot
```

Each epoch count is one independent trial, not a single model expected to
continue forever: the study tests multiple model types, both learning-rate
policies, and several seeds. Every trial starts from a fresh initialization
for a fair comparison. The live window keeps prior curves instead of clearing
at the end of each trial. It compares validation loss by epoch and by measured
training/evaluation seconds; solid lines are constant \(c\), dashed lines
are \(\lvert loss/4\rvert\), and colors distinguish model types. The terminal
prints each current trial's model, seed, policy, epoch, losses, and accumulated
compute seconds. Plotting and terminal-update time are excluded from the
reported compute-time axis. Close the window after the run completes.

For the loss-based run, epoch 1 uses the initial mean training objective
before any updates; each later epoch uses the previous epoch's mean training
objective. Thus Adam's learning rate for epoch \(t\) is
\(\lvert L_{t-1}/4\rvert\). The constant \(c\) is 0.01 for regression and
0.003 for classification, matching the existing pilot settings. The formula
is intentionally not clipped or normalized: it can produce a very large
learning rate, and non-finite loss or parameters are recorded as a diverged
run rather than hidden.

The default study uses three seeds, 80 regression epochs, and 30
classification epochs. Its timestamped output contains per-run results,
per-epoch losses, learning rates and compute times, aggregate metrics,
validation-loss versus epoch/compute plots, and the full configuration.
These are pilot measurements, not proof that either learning-rate rule or
architecture is generally better.

## Running tests and experiments

From the repository root, first enter this folder. Install requirements only
if your Python environment does not already have them:

```powershell
Set-Location .\ML\Research
python -m pip install -r requirements.txt
```

Run the checks before a benchmark:

```powershell
python -m tests.test_adaptive_neuron
python -m tests.test_digit_prediction
```

Each research command below is a separate experiment runner. It creates fresh
model fits for its configured tasks/seeds; these are not epochs of one model
that is expected to continue into the next command.

| Goal | Command | Default workload |
| --- | --- | --- |
| Watch one parallel adaptive model train | `python -m experiments.train_demo` | One 24-neuron, 300-epoch run with a live graph. |
| Compare parallel/stacked models on synthetic functions | `python -m experiments.compare_architectures` | 36 fits: 3 functions × 4 architectures × 3 seeds. |
| Compare classifiers on digits and synthetic sequences | `python -m experiments.ai_task_benchmark` | 12 fits: 2 tasks × 2 models × 3 seeds. |
| Compare both learning-rate rules across the three levels | `python -m experiments.learning_rate_study --live-plot` | 60 fits: 10 task/model settings × 2 policies × 3 seeds. |

The comparison commands use their full defaults for the results reported in
the paper. They may take longer than the unit tests. Each run prints its new
timestamped output folder under `results/`; inspect `summary.json`,
`aggregate.csv`, and `per_run.csv` there. A reduced-seed or reduced-epoch run
is useful as a smoke test, but should not be substituted for the paper's
full-run results. The separate image and text demos, including custom-image
prediction, are documented in [simple_model/README.md](./simple_model/README.md).

## Small language model

The from-scratch decoder-only Transformer is in [`Small_LLM/`](./Small_LLM/).
See its [README](./Small_LLM/README.md) for the Colab clone/train/generate
commands, checkpoint resume instructions, and dataset notes.

## Quick glossary

- **MSE (mean squared error):** the average squared difference between a
  model's numeric predictions and the correct values; lower is better.
- **MLP (multilayer perceptron):** a conventional feed-forward neural network
  made from dense layers and activation functions.
- **Stacked adaptive network:** adaptive neurons in one layer feed an
  adaptive neuron in the next layer. This differs from the parallel bank,
  where each neuron reads the original input independently.
- **Synthetic token task:** an artificial four-symbol sequence generated by a
  simple rule; it is not real text or a language-model benchmark.
- **Matched MLP:** a conventional MLP whose trainable parameter count is
  chosen to be close to the adaptive model's count. Similar parameter counts
  do not guarantee equal runtime or equally tuned models.

## Run the experiment

From the repository root, use the Python interpreter with PyTorch and
Matplotlib installed:

```powershell
cd .\ML\Research
python -m experiments.train_demo
```

Defaults are designed to be manageable on a CPU laptop: 24 neurons, 2,048
training examples, batches of 256, and 300 epochs. The plot updates while
training. Close the plot window to finish the process.

Options can scale the experiment up or down:

```powershell
python -m experiments.train_demo --width 32 --samples 4096 --epochs 500 --batch-size 256
python -m experiments.train_demo --width 8 --samples 512 --epochs 50 --no-live-plot
```

Each run creates a timestamped directory under `results/` containing:

- `training_progress.png`: training/validation loss and each neuron's contribution share.
- `metrics.csv`: epoch metrics and individual neuron significance values.
- `config.json`: seed, model settings, and data domains.
- `summary.json`: final validation and held-out metrics.
- `model_state.pt`: saved PyTorch state dictionary.

The training and validation examples use the target
`f(x1, x2) = x1*x2 + sin(x1)` over `[-2, 2]`. An IID held-out test set from
that same domain and a separate extrapolation set from `[-3, 3]` are evaluated
only after training; neither is used for pruning or optimization.

These runs are exploratory, not paper-quality evidence by themselves. A
research comparison still needs matched baselines, multiple seeds, documented
hardware/software versions, and analysis across more than one target function.

## Tests

```powershell
python -m tests.test_adaptive_neuron
```

## Compare architectures

The benchmark evaluates all three architectures on three synthetic functions,
with identical train/validation/test data per seed and an additional
out-of-domain extrapolation set. The conventional MLP is parameter-matched
separately to each adaptive architecture. It records per-run and mean/std
metrics and saves a comparison plot.

```powershell
python -m experiments.compare_architectures
```

The laptop-friendly defaults use three seeds, 1,024 training samples, and 80
epochs. Increase `--seeds`, `--epochs`, or `--samples` for more evidence. Each
benchmark run saves `config.json`, `per_run.csv`, `aggregate.csv`,
`comparison.png`, and `summary.json` under a new timestamped results folder.
This is a pilot comparison, not a fully tuned benchmark: the models use the
same optimizer and epoch count, but their convergence rates and compute costs
differ. A paper-quality study should tune the baseline too and compare both
accuracy and compute budget.

## Image and token tasks

Run the classification and next-token pilot:

```powershell
python -m experiments.ai_task_benchmark
```

This compares the adaptive classifier to a parameter-matched MLP on
scikit-learn's local 8×8 handwritten-digits dataset and on a generated
four-symbol next-token rule. The token data are synthetic and are **not**
natural language. Results are written to a timestamped directory with
per-seed data, aggregate statistics, configuration, and a plot.

## Paper draft

The paper draft is kept locally and intentionally excluded from this GitHub
repository. It is not covered by the code license.

## Paper structure

A standard machine-learning paper can use this structure:

1. Title and abstract
2. Introduction and research question
3. Related work
4. Methods: mathematical definition, architectures, losses, and training
5. Experimental setup: datasets/functions, baselines, parameter matching,
   seeds, hardware, and metrics
6. Results
7. Ablations and analysis
8. Discussion, limitations, and threats to validity
9. Conclusion
10. References

Report measured results separately from hypotheses and interpretations. Do not
claim novelty or superiority based only on these synthetic experiments.
