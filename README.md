# OSTC: Online Object State Transition Classification

![Online frame-wise object state change classification](downstream/teaser_ostc.png)

OSTC labels each incoming frame of a procedural video as **background**, **initial/transitioning**, or **end state**, using only the current and past frames. It uses a frozen LongCLIP backbone, a GRU over past frames, and LLM-generated descriptions of each state.

## Setup

```bash
pip install -r requirements.txt   # Python 3.10
```

Download the cropped HowToChange clips ([Google Drive](https://drive.google.com/drive/folders/1ujTZVVF3wu4D-EVI4HizOYifXGznEsB5?usp=drive_link)) into `data_samples/clips_cropped/`. The original videos are available from the [HowToChange release](https://github.com/facebookresearch/VidOSC).

## Usage

Set `ckpt_path` in each script before running it.

| Step | Command | Output |
|---|---|---|
| Train | `run.ipynb` | checkpoints in `CHECKPOINT_DIR` |
| Evaluate | `python eval.py` | `results/results.json` |
| Summarize metrics | `python summarize.py` | `results/result_summary.csv` |
| Per-video predictions | `python save_results.py` (with descriptions)<br>`python save_results_baseline.py` (without) | CSV with predicted and ground-truth labels |
| Render a video | `python visualize.py` | `rendered_videos/` |

Checkpoints from the end of training (`final_model.pt`) are saved as `{"model_state": ..., "optimizer_state": ...}`. Intermediate checkpoints (`model_state_*.pth`) are saved as a plain `state_dict`.

## Data

- `data_samples/train.csv`, `test.csv`: train/test split (4,071 / 712 videos) with interval annotations.
- `data_samples/multiclass_descriptions.json`: LLM-generated initial, transitioning, and end state descriptions for 409 OSCs, generated with `scripts/get_multiclass_llm_descriptions.py` and converted with `scripts/json_helper.py`.

## Results

Metrics are averaged over the 712 test videos. End-state IoU is averaged over the 479 test videos that contain end-state frames.

| Method | Acc | F1 | Prec | End F1 | End IoU |
|---|---:|---:|---:|---:|---:|
| VidOSC (multitask) | 38.07 | 17.21 | 13.52 | 1.37 | 1.64 |
| VidOSC (single-task) | **53.15** | 34.23 | 35.72 | 31.51 | 36.91 |
| Ours | 49.50 | 31.91 | 31.25 | 31.25 | 36.92 |
| Ours + LLM descriptions | 51.54 | **41.80** | **49.66** | **34.73** | **41.36** |

Metrics for the two OSTC rows are in `results_baseline/` and `results_LLM/`, and per-video test predictions are in `inference_results/`.
