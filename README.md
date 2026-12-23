# Paired versus single-view interpretation of pediatric wrist radiographs by multimodal language models and convolutional neural networks

## Reproduction

Use Python 3.11 or 3.12 and a CUDA GPU for network training. Run from this directory with Python assertions enabled. Allow at least 30 GB of local storage. Use a new working directory for each independent run. The default is `work/`. Set `WRIST_WORK` to change it.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-train.txt
python prepare.py
python train.py
python readings.py
```

Install compatible CUDA builds of PyTorch and torchvision for the local hardware. For analysis without training, use `requirements.txt`. Dependency ranges are provided for installation. The original environment was not locked.

### Cohorts

`prepare.py` downloads [GRAZPEDWRI-DX](https://doi.org/10.6084/m9.figshare.14825193) and [PediURF](https://doi.org/10.6084/m9.figshare.29998954) and checks archive sizes and checksums. Use each collection under its source terms. If supplied separately, place the external train.csv and test.csv in the working directory before preparation.

The pipeline selects one eligible examination per internal patient, checks agreement with fracture classifications and excludes the software-check sample. It selects complete distal fracture pairs from both external partitions. Each projection is converted to grayscale, proportionally resized and padded to 320 × 320 pixels.

### Network scoring

`train.py` fine-tunes DenseNet-121 and ConvNeXt-Tiny on identical patient partitions. Each outer fold assigns approximately 60% to training, 10% to checkpoint selection, 10% to threshold calibration and 20% to testing. Validation AUROC selects the checkpoint. Rerun the command to resume from saved epochs.

`analyze.py` applies the primary rule of scores strictly greater than 0.50 to individual, mean and maximum scores. Secondary analyses evaluate 0.10, 0.25, 0.50, 0.75 and 0.90 and the 90th percentile of negative calibration scores within each fold, architecture and rule. The binary columns in the training exports use calibration cutoffs. The analysis reconstructs fixed-cutoff decisions from continuous scores. External classifications require at least three of five positive votes after applying each rule within each fold.

### Reading protocol

By default, `readings.py` prepares the manifest and counts requests without sending images. It contains the exact Appendix A prompts and model identifiers. Each image is a separate PNG. Individual views and paired images are read in independent requests. A deterministic subset receives repeat, reversed and structured readings. The last structured answer is the examination decision.

The following optional command sends images through OpenRouter and incurs charges. Confirm permission to transmit the images. Set `OPENROUTER_API_KEY` privately to a dedicated nonrenewing key capped at USD 100 or less. Use a single process. Set a smaller limit to run in batches.

```bash
python readings.py --send --limit 77220
```

The local runner sends requests sequentially, retains provider default sampling and reasoning settings, and records attempts in SQLite. Completed binary answers are accepted directly. For standard readings the parser also recognizes an unambiguous standalone plain or bold binary line at the beginning or end of a stored response excerpt with normal completion. Structured readings require three binary values. Review unresolved attempts before adding `--retry` to a bounded run. Interrupted requests may incur repeat charges. Completed classifications are skipped.

### Statistical analysis

After both scoring stages finish, run the following commands. Replace the example path with the directory printed by the analysis script.

```bash
python analyze.py
python tables.py --results work/paper_analyses/RUN_DIRECTORY
python figures.py --results work/paper_analyses/RUN_DIRECTORY
```

Add `--radiographs` to the figure command to assemble the illustrative pair from the downloaded originals. The main tables and plots use the selected run's outputs. No precomputed results are required.

The analysis checks split membership, image hashes, calibration cutoffs, examination alignment and coverage. It computes exact binomial intervals, paired percentile intervals from 20,000 examination-level resamples, exact McNemar and Fisher tests and conditional odds ratios. Bonferroni adjustments are separate by comparison family. The calibration sample is distinct from validation and test samples. External performance is restricted to sensitivity.

These scripts reorganize the study workflow for local execution. They use local paths and a sequential request journal in place of hosted notebook sessions and parallel scheduling. Commercial model updates, repeated sampling and GPU operations can change individual predictions. No images, weights, credentials, response logs or result tables are distributed.
