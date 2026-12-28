# SaRoCo experiments with DATE

This extension starts from `reproduction/colab-t4` at `603a47a`. It uses DATE's existing ELECTRA discriminator, CLS-based RMD head, RTD head, optimizer, scheduler and checkpoint loop. The discriminator starts from random weights. Only the Romanian tokenizer vocabulary comes from the BERT repository.

**Headline limitation.** The official training CSV has an empty title for every regular article. A headline-only regular-news detector cannot be trained from this release. The headline experiment trains on regular bodies and evaluates headlines. Both evaluation fields use the same training inputs with a matched seed. A pure headline run fails explicitly.

## Local setup

Use the repository root on Linux x86-64 or macOS arm64. Install Git, curl and uv. The lock selects Python 3.10, PyTorch 2.8.0, Transformers 3.0.2 and tokenizers 0.13.3. The Linux build uses CUDA 12.8. Use `--cpu` for CPU runs. SaRoCo needs no NLTK downloads.

```bash
git switch extension/saroco
uv python install 3.10
uv sync --locked --python 3.10
uv run --locked python datasets/saroco.py
PYTHONPATH=.:simpletransformers uv run --locked python -m unittest discover -s tests -v
uv run --locked python run.py saroco --smoke --cpu
```

The smoke run uses 32 regular training documents, four validation documents per class and two updates. Contaminated smoke runs add the rounded number of training anomalies. Smoke runs reject `--test`. The loader checks SHA-256 hashes and caches the three CSVs and vocabulary in `datasets/saroco/`. The training runner also prepares missing files automatically.

## Experiment commands

Run these from the root locally or on RunPod. Each command defaults to 5,000 optimizer updates and seed 42. A second invocation with the same configuration and seed resumes or skips a completed run. Add `--seeds 42 43 44` for independent repetitions.

```bash
# Regular bodies, fixed-pattern comparison with safe attention and token filtering
uv run --locked python run.py saroco --text bodies --masking fixed

# Regular bodies, length-aware RMD and corrected attention
uv run --locked python run.py saroco --text bodies --masking corrected

# Training contamination
uv run --locked python run.py saroco --text bodies --contamination 5
uv run --locked python run.py saroco --text bodies --contamination 10
uv run --locked python run.py saroco --text bodies --contamination 15

# Body-trained detector evaluated on headlines
uv run --locked python run.py saroco --train-text bodies --text headlines

# Longer contexts
uv run --locked python run.py saroco --text bodies --max-length 256
uv run --locked python run.py saroco --text bodies --max-length 512
```

After freezing a configuration, repeat its command with `--test`. For example, the following loads the completed final model or finishes training first. Test labels enter the evaluator only after saving the final weights.

```bash
uv run --locked python run.py saroco --text bodies --masking corrected --test
```

For matched headline and body comparisons, intersect the two score CSVs on `index` and `label` within each split. The available fields differ by class. Full-split metrics include every scorable row for that field.

## RunPod

Use a Linux x86-64 GPU pod with persistent storage at `/workspace`. From the local checkout, create a bundle if the branch is unpublished and upload it to `/workspace/date.bundle`.

```bash
git bundle create /tmp/date.bundle extension/saroco
```

On the pod, set up the checkout and run the smoke test.

```bash
cd /workspace
git clone --branch extension/saroco --single-branch /workspace/date.bundle date
cd date
python -m pip install uv==0.14.0
uv python install 3.10
uv sync --locked --python 3.10
nvidia-smi
uv run --locked python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); x = torch.ones(8, 8, device="cuda"); print((x @ x).sum().item())'
uv run --locked python datasets/saroco.py
uv run --locked python run.py saroco --smoke
```

For a published branch, use `https://github.com/voaidesr/date.git` as the clone source. All commands in the experiment section use the persistent `/workspace/date/runs` directory by default. Change it with `--output /workspace/date-runs`. Repeat the same arguments after interruption.

## Colab

Open [SaRoCo.ipynb](SaRoCo.ipynb) in Colab, select a GPU runtime and run all cells. When prompted, select the local `date.bundle` created above. The notebook clones `extension/saroco` from the bundle. This works with an unpublished branch. If you already uploaded the bundle to `/content/date.bundle`, the notebook uses that copy. For a published branch, set `SOURCE = "https://github.com/voaidesr/date.git"`.

The first cell installs the locked environment. The second checks CUDA, prepares SaRoCo and runs the two-update smoke test. The last launches the full 5,000-step regular-body experiment and evaluates the final checkpoint on the test split. For validation only, remove `"--test"` from the last cell.

Set `USE_DRIVE = True` to persist runs in `MyDrive/date-runs`. Re-run with identical parameters and the same output directory to resume. To run a different experiment, change `OPTIONS` in the first cell.

| Experiment | OPTIONS |
|---|---|
| Corrected | `[]` |
| Fixed | `["--masking", "fixed"]` |
| 5% | `["--contamination", "5"]` |
| 10% | `["--contamination", "10"]` |
| 15% | `["--contamination", "15"]` |
| Headline transfer | `["--train-text", "bodies", "--text", "headlines"]` |
| Longer contexts | `["--max-length", "256"]` or `["--max-length", "512"]` |

## Data and split checks

The [official SaRoCo release](https://github.com/MihaelaGaman/SaRoCo/tree/1fcc99451aac65b2f1509184b13c3faa3d041d5e/data) supplies `index,title,content,label`. The pinned CSVs contain 56,000 rows. The repository README describes 55,608 articles. The counts below come from the files. Each pair is regular / satire.

| Split | CSV rows | Nonempty bodies | Nonempty headlines | Scorable headlines |
|---|---:|---:|---:|---:|
| Train | 18,000 / 18,000 | 18,000 / 17,944 | 0 / 18,000 | 0 / 17,989 |
| Validation | 5,000 / 5,000 | 4,985 / 4,681 | 5,000 / 4,994 | 5,000 / 4,984 |
| Test | 5,000 / 5,000 | 4,935 / 4,794 | 5,000 / 5,000 | 5,000 / 5,000 |

Blank fields are excluded within the original split. Eleven training and ten validation satire headlines contain only special tokens after WordPiece tokenization. A score needs at least one eligible token. The runner records excluded evaluation IDs and missing counts. All nonempty bodies have eligible tokens. A training document with no eligible tokens triggers an error to protect the requested contamination fraction.

The loader strips surrounding whitespace. It keeps internal whitespace, casing, Romanian diacritics, punctuation, short words and the dataset's `$NE$` markers. The [Romanian cased tokenizer](https://huggingface.co/dumitrescustefan/bert-base-romanian-cased-v1/tree/37fb0ffb4bc4f7c4cde429626775685fb18f234f) splits the marker into WordPieces. The 50,000-entry vocabulary determines embedding sizes, generator outputs and replacement IDs. The locked tokenizer receives `do_lower_case=False` explicitly.

Training includes all regular bodies. For a contamination percentage p, add round(18000 × p / (100 − p)) distinct satire documents from the training split. The seed determines a shuffled prefix so larger ratios contain the smaller samples. The 5%, 10% and 15% runs add 947, 2,000 and 3,176 articles respectively. These are document ratios. Window sampling weights long documents more heavily during optimization.

Validation loss uses regular validation windows with a repeatable corruption draw. Validation AUROC and AUPRC use both labels. The final optimizer step determines the checkpoint. There is no selection by validation rank or test performance. The standalone data audit counts labels in all splits. Training and validation never consume test rows.

## Methodology and changes from reproduction

The AG News baseline supplies four discriminator layers, hidden size 256, embedding size 128, dropout 0.5, random replacement, RTD weight 50, RMD weight 100, AdamW, weight decay 0.1 and learning rate 1e-5. The plateau scheduler is inherited. Its default patience of 100,000 keeps the rate constant for 5,000 updates. The warmup setting applies to the linear scheduler only. Use `--sched_params_opt linear` to select it. Run `uv run --locked python run.py saroco --help` for the training options.

SaRoCo's length includes CLS and SEP. A maximum of 128 permits 126 content positions. The reproduction scripts retain their existing content lengths of 128 for AG News and 498 for 20Newsgroups, with two extra positions. They keep their 50/50% and 25/25% mask settings respectively. Use a fresh output directory for comparisons with the reproduction commit because its completed results may already exist under `runs/`.

| Change | Reason and effect |
|---|---|
| Attention and loss masks | The old classifier could attend to padding. A mask from original IDs now reaches both transformer paths during training and evaluation. PAD is invisible as a key/value. CLS, SEP and other non-padding special tokens remain visible. CLS feeds RMD. RTD, MLM, replacement and token scores exclude every tokenizer special ID, including UNK. This corrects the token objectives and can change reproduction results. |
| Random replacement | The old sampler assumed a contiguous English ID range and still ran the generator. Uniform draws now use all non-special vocabulary IDs. The random path skips unused MLM computation. A learned generator is optional with `--random_generator 0`. RTD target 1 means the token actually changed. A collision with the original yields 0. RMD still predicts the requested pattern. |
| RMD pattern assignment | Fixed prefixes can coincide on short inputs. The reproduction also forced the first position and could mask SEP. Corrected mode uses a seeded, predefined dictionary for each eligible length, preserving the original bank for full windows. This changes the conditional pattern distribution. |
| Evaluation | The old inference loop overwrote a training pattern and could include the true SEP position in the score. Clean inference now uses one pass and leaves the bank intact. Training mode resumes after validation so dropout works. Validation corruption draws are repeatable. These fixes affect all three datasets. |
| Document aggregation | SaRoCo uses contiguous, non-overlapping windows and averages eligible token scores over the whole document. This prevents a short tail from receiving the same weight as a full window. The existing reproduction datasets retain their window stride and mean of window scores. |

### Why condition RMD on length?

For n eligible positions, the corrected short-window bank chooses k = max(1, floor(n × fraction + 0.5)). It uses distinct k-position patterns and stable class IDs determined by `--mask-seed`. For the default 50% target, eight positions already permit 70 distinct patterns. Fewer than eight positions cannot support 50 equal-size masks. The bank uses a deterministic subset of the 50 output classes when necessary. With one feasible pattern the row contributes RTD only. A single token is always selected. The model still learns a categorical RMD task over predefined masks, with a length-dependent mapping. The intended pattern can remain partly hidden when a random replacement equals the original.

In the 9,994 nonempty validation headlines, the 126-position fixed bank with seed 42 and forced first eligible token produced at least one collision on 2,446 rows. Ten rows had no eligible positions. Of the 9,984 scorable rows, 1,301 had fewer than eight eligible tokens. This audit enumerated all 50 projections per headline without training. `--masking fixed` isolates the pattern change while retaining corrected attention, token filtering and score orientation. It deliberately retains the projection ambiguity.

## Outputs and validation

Each configuration and seed writes to `runs/saroco/<train>-<eval>-<masking>-c<percent>-<hash>/<seed>/`.

- `config.json` records settings, revisions, seed, counts and exclusions.
- `training.csv` records loss per update. `evaluations.csv` records validation loss, PL_RTD metrics and elapsed seconds at step 1, every 500 steps by default and the final step.
- `checkpoint.pt` holds the latest optimizer, scheduler, sampler position, model and RNG state. `model/` contains final weights, tokenizer and model configurations.
- `result.json` and `validation_scores.csv` contain validation metrics and raw scores. `--test` adds `test.json` and `test_scores.csv`.
- PNGs show training loss, validation AUROC, class distributions, ROC, precision-recall and up to 48 eligible WordPieces from the first scorable example of each class.

DATE's internal PL_RTD is the probability of an original token. Exported anomaly scores use its complement, so larger scores indicate satire. AUROC and trapezoidal AUPRC use label 1. The runner checks them against DATE's inlier-oriented AUROC and outlier AUPRC. A perfect-ranking fixture verifies the direction.

CPU checks covered all ten reproduction classes, SaRoCo smoke runs at 128, 256 and 512, and interruption with identical resumed losses and scores. The test reporting path used synthetic rows. The vendored SimpleTransformers suite has 18 failures and two collection errors on both branches in the offline locked environment. It expects missing modules, pretrained assets and older constructor signatures. GPU execution and full experiments remain unverified.

SaRoCo is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Cite Rogoz, Găman and Ionescu, *SaRoCo: Detecting Satire in a Novel Romanian Corpus of News Articles*, ACL 2021. [Citation](https://github.com/MihaelaGaman/SaRoCo/blob/master/citation.bib).
