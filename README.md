# Multimodal Affective Computing

Research code for the master’s thesis *Toward Adaptive VR for Relaxation: Exploring Multimodal Sensing and Response Estimation*.

[Thesis experiments](#thesis-experiments) · [Unity scene and experiment settings](docs/UNITY-EXPERIMENT.md) · [Repository layout](#repository-layout) · [Setup](#setup) · [Run the experiments](#run-the-experiments) · [Read the outputs](#read-the-outputs) · [中文说明](README_zh.md)

## What this project does

In the VR study, participants viewed a point-cloud rendering of Monet’s *Water Lilies*.
The renderer varied motion intensity and frequency across nine settings. After each
70-second exposure, participants rated how they felt.

The thesis asks whether an adaptive VR system could use those settings and the
viewer’s recorded signals to estimate an individual response. The starting point is the average rating that other participants gave
the same scene. The central test is whether **video, gaze, head motion, EEG and ECG**
can improve that estimate for someone the model has never seen.

This repository turns the recordings and questionnaires into the analyses in
Chapter 5 and Appendix C. It aligns signals with Unity events, checks signal quality,
builds representations, trains and compares models, and verifies the resulting
predictions and tables. It also contains experimental real-time and Unity tools.
The thesis evaluates offline estimates of ratings for completed exposures.
Whether live adaptation improves a viewer’s experience remains an open question.

## Thesis experiments

| Research question | Experiment | Where to start |
| --- | --- | --- |
| **RQ1 · How did ratings vary with motion?** | Fit mixed-effects models to 15 participants’ ratings across nine settings. Examine how intensity, frequency and their interaction relate to relaxation, calmness, pleasantness and discomfort. | [Subjective analysis](analysis/thesis/rq1_subjective_analysis.py) · Figure 5.1 and Tables 5.2–5.3 |
| **RQ2 · Can sensors improve estimates for a new viewer?** | Compare handcrafted, temporal CNN and frozen pretrained representations. Test Simplex, ridge regression on concatenated features and HEALNet against simple baselines. Measure each stream’s contribution by using it alone and by removing it. | [Prediction pipeline](scripts/rq2_pipeline.py) · [Baselines](analysis/thesis/median_baselines.py) · Figure 5.2 and Tables 5.4–5.6 |
| **RQ3 · What information do the signals contain?** | Use linear probes to recover the motion setting and estimate a viewer’s deviation from the group mean. Compare video, physiology, behaviour and combined inputs before fusion. | [Representation probes](analysis/thesis/run_representation_audit.py) · [Source comparisons](analysis/thesis/run_source_group_audit.py) · Figure 5.3 and Table 5.7 |
| **Follow-up analysis** | Examine individual differences, correlations between interpretable features and ratings, and how the associations change after accounting for the visual condition. | [Participant analysis](src/mac/analysis/participant_exploration/) · Tables 5.8–5.9 and C.8–C.15 |

The interview themes in RQ1 were coded manually. The PDF check verifies the reported
contributor counts. It cannot independently reproduce the coding decisions.

### How the benchmark works

- **One rating per exposure.** Each 70-second interval contains seven ten-second windows. The windows provide signal features for a single rating on a 1–7 scale.
- **One participant held out at a time.** Nine participants qualified for the five-stream benchmark. Each fold trains on seven, selects settings on one and tests on the remaining participant. Everyone serves as the test participant once.
- **A common reference.** The *condition anchor* is the training group’s mean rating for the same motion setting. The model learns a correction to that mean. For one of the 81 exposures, no window passed quality checks across all five streams. RQ2 uses the anchor for that exposure and RQ3 evaluates the other 80.
- **Comparable errors.** The evaluation averages predictions across three seeds before scoring and gives each participant equal weight. Mean absolute error (MAE) is reported in rating points. Lower values indicate more accurate estimates.

**Main finding.** Motion settings were associated with group differences in ratings,
but no five-stream model consistently improved on the condition anchor. The probes
recovered motion settings most clearly from video. Estimating how an individual
viewer differed from the group proved harder.

## Repository layout

The `mac` package brings together the recording and runtime tools from
[Relax-Model](https://github.com/Linkbreathe/Relax-Model) and the encoder and
fusion experiments from [real-time-vis-physio-fusion](https://github.com/Linkbreathe/real-time-vis-physio-fusion).
The [merge map](docs/MERGE-MAP.md) traces the original paths into this repository.

| Directory | What belongs here |
| --- | --- |
| [`analysis/thesis/`](analysis/thesis/) | Thesis entry point, statistical analyses, model comparisons, representation probes and verification. Start with [`reproduce.py`](analysis/thesis/reproduce.py). |
| [`analysis/`](analysis/) | Additional offline analyses, including participant-specific experiments, supplementary comparisons and recorded adaptive replay. |
| [`src/mac/`](src/mac/) | Shared Python package used by both the thesis experiments and the runtime tools. |
| [`scripts/`](scripts/) | Individual runners for preparing data, extracting embeddings, training models and running ablations. |
| [`configs/`](configs/) | Dataset, model, experiment and runtime settings. The thesis replay reads its paths from the command line. |
| [`data/contracts/`](data/contracts/) | Expected input tables, labels, features and outputs. Study files stay local. |
| `weights/` | Pretrained model checkpoints used during feature extraction. |
| `artifacts/` | Generated files. Thesis runs live under `thesis/<run>/` and older results under `legacy/`. |
| [`integrations/unity/`](integrations/unity/) | C# bridge and [UDP message protocol](integrations/unity/PROTOCOL.md) for recording predictions and recommendations in Unity. |
| [`tests/`](tests/) | Checks for data alignment, participant splits, model behaviour, numerical results and runtime compatibility. |
| [`docs/`](docs/) and [`Auxiliary/`](Auxiliary/) | Reproduction notes, architecture references, project history and research notes. |

### Inside `src/mac/`

| Stage | Modules | Responsibility |
| --- | --- | --- |
| Prepare | `data/`, `preprocessing/` | Read sessions, align event markers and labels, segment signals and apply quality checks. |
| Represent | `features/`, `encoders/` | Compute signal descriptors and extract embeddings from pretrained models. |
| Predict | `models/`, `fusion/`, `tasks/`, `training/` | Train individual predictors and combine streams for regression or classification. |
| Evaluate | `evaluation/`, `analysis/`, `reporting/` | Score held-out participants, investigate individual differences and summarize experiments. |
| Run | `realtime/`, `adaptive/` | Replay recordings, produce recommendations in shadow mode or run the separate experimental controller. |

## Setup

### 1. Install the environment

Use **Python 3.11** and Bash on Linux or WSL. Run all commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e . -r requirements-dev.txt
python -m analysis.thesis.reproduce --help
```

You can run the standard tests without the original recordings.

```bash
python -m pytest -m "not external and not integration and not slow"
```

### 2. Configure the study inputs

The replay below uses the original study files, saved feature tables and cached
representations. A fresh checkout contains the code and input specifications.
You need authorized local copies of the study inputs to reproduce the experiment.

```bash
cp -n .env.example .env.thesis
```

Edit `.env.thesis` using [the example](.env.example). Use paths visible to the
shell running Python. For example, a Windows folder on drive C is under `/mnt/c/` in WSL.

| Variable | Set it to |
| --- | --- |
| `RAW` | Recording directory, normally `data/waterlilies/` |
| `LABELS` | Directory containing `4. Painting Reflection (Responses).xlsx` |
| `SOURCE` | Project root containing `artifacts/cross_project_alignment_2026-07-16/` |
| `SHARED` | Directory containing the frozen `contract/`, `windows_results/` and `combined/combined_oof_predictions.csv` |
| `CACHE` | Directory containing `condition_embeddings.pt` and `window_embeddings/` |
| `FEATURES` | Path to the participant-level feature table `participant_condition_features.csv` |

Keep `.env.thesis`, participant records, trained models and generated runs local.
For the separate `mac` CLI, copy [`configs/local.example.yaml`](configs/local.example.yaml)
to `configs/local.yaml` and edit the data paths and device there. The thesis replay
only needs `.env.thesis`.

## Run the experiments

### Replay with saved representations

Choose an unused run name. The runner rebuilds and checks the participant splits,
reuses the saved representations, refits the downstream models, runs the ablations
and probes, and compares 2,430 predictions with the reference predictions.

```bash
source .env.thesis
RUN=replay-01

python -m analysis.thesis.reproduce --run "$RUN" \
  --raw-root "$RAW" --labels-root "$LABELS" --source-root "$SOURCE" \
  --shared-root "$SHARED" --cache-root "$CACHE" --feature-file "$FEATURES"
```

For a closer look at one stage, use `--stage` with the same run name. For example,
after the prediction and ablation stages have finished, this rebuilds the baseline
comparisons and sensitivity analyses from their saved outputs.

```bash
python -m analysis.thesis.reproduce --run "$RUN" --stage diagnostics
```

### Recompute features or retrain encoders

| Goal | Change to the replay command |
| --- | --- |
| Recompute participant features from recordings | Replace `--feature-file "$FEATURES"` with `--thesis-root "$THESIS" --features-python "$FEATURES_PYTHON"`. |
| Recalculate dynamic texture and retrain the temporal CNNs | Add `--retrain`. |
| Extract frozen embeddings again | Replace `--cache-root "$CACHE"` with `--extract-embeddings --ecg-weights "$ECG" --eye-weights "$EYE"`. This step requires CUDA and locally cached pretrained weights. |

Set `THESIS` to the analysis project containing `chapters/` and `derived/`, and
`FEATURES_PYTHON` to the Python executable with NeuroKit2 and pyxdf. For embedding
extraction, `ECG` and `EYE` point to the ECGFounder and InceptionTime weights.
The [detailed reproduction guide](docs/THESIS-REPRODUCTION.md) covers the other cached
models, dependency versions and Windows/WSL training steps.

## Read the outputs

`artifacts/thesis/reproduction-v1/` shows the results of one completed thesis replay on this machine.

For a new run, look under `artifacts/thesis/<run>/`. The following paths are relative to that directory.

| What to inspect | File or directory |
| --- | --- |
| Participant assignments, condition labels and valid windows | `contract/` and `rebuilt/equivalence.json` |
| Mean ratings and estimated condition effects | `rq1/means.png` and `rq1/rq1_subjective_effects_fc15.csv` |
| Five-stream models and simple baselines | `combined/group_summary.csv` and `baselines/median_baseline_summary.csv` |
| Single-stream results and the effect of removing a modality | `combined/single_modality/`, `combined/modality_ablation/` and `diagnostics/` |
| Information accessible before fusion | `rq3/outputs/main_table.csv` and `rq3/source_group_audit/outputs/source_group_summary.csv` |
| Participant-level follow-up analyses | `posthoc/summary.csv` and `posthoc/physiology.csv` |
| Prediction errors against the reference run and optional PDF checks | `verification.json` |

For the model comparison, select `metric=model_mae` and `aggregation_level=seed_averaged`
in `combined/group_summary.csv`. Multiply `participant_macro_mean` by **6** to convert
normalized error to rating points. The baseline column `mae_points` already uses rating points.

### Optional verification against the thesis PDF

Install Poppler so that `pdftotext` is available. Use the 92-page thesis PDF with
the original table layout. This step updates `verification.json` in the selected run.

```bash
python -m analysis.thesis.reproduce --run "$RUN" --stage verify \
  --shared-root "$SHARED" --paper "/path/to/thesis.pdf"
```

The verifier exits with a nonzero status when it finds differences. Two known
discrepancies concern the median heart rate and RMSSD printed on page 40.
Compare `posthoc/physiology.csv` with the `p40 ECG medians` entry in `verification.json`.

Further reading in Chinese · [Project guide](README_zh.md) · [Code map](docs/code-map.md) · [Thesis reproduction guide](docs/THESIS-REPRODUCTION.md)
