# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A seminar project (Bio-Inspired AI, Uni Hamburg) comparing two generative methods on the huggan/pokemon dataset at 64x64: DDPM (sampled with DDIM) and flow matching. They are compared on training time, generation time, image quality (KID, FID) and diversity, for a paper of about 5 pages (`short_paper_generic/`, LaTeX). Autoguidance is an optional addition at sampling time.

## Commands

Use the project's virtual environment: `.venv/bin/python`. The device is chosen automatically (CUDA, then Apple MPS, then CPU).

```bash
# Build the 64x64 image cache (downloads the dataset once) and outputs/real_samples.png
.venv/bin/python data.py

# Checks that need no trained model; each script runs all of its checks and prints "ok" per check
.venv/bin/python check_ddpm.py
.venv/bin/python check_ddim.py
.venv/bin/python check_flow.py
# A single check: call its function directly
.venv/bin/python -c "import check_ddim; check_ddim.check_visited_steps()"

# Train (re-running the same command resumes from <out>/latest.pt). The final runs used exactly these settings:
.venv/bin/python -u train_ddpm.py --steps 40000 --base-channels 64 --schedule cosine --ema-decay 0.9995 --save-every 2500 --data data/pokemon_64_clean.pt --out outputs/ddpm_full_cosine
.venv/bin/python -u train_ddpm.py --method flow --steps 40000 --base-channels 64 --ema-decay 0.9995 --save-every 2500 --data data/pokemon_64_clean.pt --out outputs/flow

# Score: 1,000 images, seed 0, 50 steps by default; writes kid*.json and a 64-image grid next to the checkpoint
.venv/bin/python score_kid.py --checkpoint outputs/flow/latest.pt
.venv/bin/python score_kid.py --checkpoint outputs/ddpm_full_cosine/latest.pt --guide outputs/pilots/BC_full_cosine/latest.pt --guidance 3
```

There is no linter, test framework or build step. A full training run takes about 14-17 hours on the M3 Pro laptop. Run long jobs in a detached tmux session with `caffeinate -is`, because background jobs started from a Claude session die when the session closes.

## Defaults that differ from the final runs

- `train_ddpm.py` defaults to `--steps 50000`, `--schedule linear` and the **uncleaned** data (`data/pokemon_64.pt`). The final runs used 40,000 steps, cosine (DDPM only) and `--data data/pokemon_64_clean.pt`.
- `sample_ddpm.py` and `sample_ddim.py` default to `outputs/ddpm/latest.pt`, which is the first (Small, linear) model, not the final one.
- `score_kid.py` compares against `data/pokemon_64.pt` (uncleaned) by default. Every reported score used this reference, so keep it, or scores stop being comparable.

## Architecture

**One network, two methods.** `model.py`'s `UNet` is shared by every method, so the comparison differs only in the loss. Its output means predicted noise for DDPM and predicted velocity for flow matching. Its time input is DDPM's whole step 0-999, and flow matching feeds its t in [0, 1] times 1000 so the range matches.

**Method objects share one interface:** `loss(model, x0)` and `sample(model, shape, generator, capture_steps, **options)`, which returns `(images, captured)`.
- `DDPM` (`ddpm.py`): noise schedule (linear or cosine), loss, and the full 1,000-step sampler.
- `DDIM(DDPM)` (`ddim.py`): only overrides `sample` (`steps`, `eta`). It needs no training of its own and loads DDPM checkpoints.
- `FlowMatching` (`flow_matching.py`): straight-line path with sigma_min = 0, sampled with Euler steps. **Time runs the other way:** t = 0 is noise and t = 1 is an image, whereas DDPM's step 999 is noise.

`train_ddpm.py` trains both methods with one loop (`--method ddpm|flow`). Its previews call the method's default sampler, so DDPM previews use all 1,000 steps and flow previews 50 Euler steps.

**Checkpoints describe themselves.** `latest.pt` holds `model`, `ema`, `optimizer`, `step`, `train_seconds`, `base_channels`, `method` and `schedule`. Every script reads the method, schedule and network size from the checkpoint, not from command-line options. Older checkpoints without `method` or `schedule` mean `ddpm` and `linear`. `sample_ddpm.load_ema` is the shared loader, and sampling always uses the EMA weights. Checkpoints are written to a temporary file and then renamed.

**Autoguidance** (`autoguidance.py`): `Autoguided` wraps a good and a weak model as one `nn.Module` returning `weak + w * (good - weak)`, so any sampler works unchanged. `load_guided` refuses models whose method or schedule differ. The weak models are `outputs/pilots/BC_full_cosine` for DDPM and `outputs/pilots/flow_weak` for flow matching (both Full size, 2,500 steps). `autoguidance.py` and `score_kid.py --guide` both pick the sampler from the checkpoint.

**Reproducibility and timing**
- Random numbers come from a CPU `torch.Generator`, so a seed gives the same images on any device. `score_kid.py` uses one generator across all batches, so seed 0 always gives the same 1,000 images.
- Recorded training time excludes previews and checkpoint saving (the clock is stopped).
- Call `utils.sync(device)` before reading a timer, because GPU work (MPS included) is asynchronous.
- Noise schedules are computed in float64 on the CPU because Apple GPUs lack float64.

**`score_kid.py` output names:**
- `kid.json` for the default 50 steps with eta 0.
- `kid_<steps>steps[_eta<e>].json` otherwise.
- `_guided_<guide folder>_w<w>` appended when guided.
- torch-fidelity caches the real images' features under `real_<stem>`.
- FID from 1,000 images is biased upwards, so it is only comparable between our own runs.

## Data

`data.py` pads each image to a square with white (no stretching), shrinks it to 64x64, drops exact duplicates, and caches a uint8 tensor of shape (N, 3, 64, 64). `PokemonDataset` serves floats in [-1, 1] with random left-right flips. `data/pokemon_64_clean.pt` (7,208 images) leaves out the source indices listed in `data/excluded_images.txt`. No script reads that file: rebuilding means calling `data.prepare(cache_file=..., exclude={...})` with those indices.

## Outputs

- `outputs/ddpm/`: first model (Small, linear).
- `outputs/ddpm_full_cosine/`: final DDPM model. It has subfolders `guidance/` (autoguidance w sweep), `samplers/` and `previews/`. New scoring runs still write to the folder's top level.
- `outputs/flow/`: final flow matching model.
- `outputs/pilots/`: 2,500-step test runs A, B, C and B+C.

Model weights (`*.pt`), `data/hf_cache/` and `.venv/` are not in git (see `.gitignore`).

## Code conventions

- Variable names follow the papers' symbols, and each module's docstring maps paper symbol to code name and cites the paper's sections and equations. Note that the DDIM paper's alpha_t is `alpha_bar` here. Keep this style when adding a method.
- Comments explain why a line exists, because the author is presenting this code in the seminar.
