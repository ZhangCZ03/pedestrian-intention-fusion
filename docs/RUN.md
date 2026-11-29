# Setup and recovery

## Watch saved outputs

Download an MP4 from [demos](../demos/README.md) and open it in a player. No Python or AWS is needed to watch it. The overview, model explanation, and result tables are readable directly on GitHub.

## Download the saved artifacts

Open the [archive-2026-11-29 Release](https://github.com/ZhangCZ03/pedestrian-intention-fusion/releases/tag/archive-2026-11-29). This is a private repository, so an account with access is required.

| Attachment | Contents |
|---|---|
| `JAAD_fusion_results.zip` | JAAD numeric features, checkpoints, training records, predictions, spatial maps, and verification |
| `PIE_pose_results.zip` | PIE body-pose records, both event-point variants, and extraction metadata |
| `pedestrian-intention-fusion-2026-11-29.zip` | A single project backup containing repository files and both artifact ZIPs |

The simplest recovery is to download the single project backup and extract it. Its `downloads/` directory already contains the two artifact ZIPs.

If you cloned or downloaded only the code repository, download the first two attachments into a `downloads/` directory at the repository root.

Raw JAAD/PIE source videos are excluded. Watching existing MP4s, recovering features, verifying saved predictions, and retraining on saved features do not require those source videos. Rendering a new replay does.

## Restore files

Open a terminal in the repository root. Use Python 3.11 or newer; this snapshot was tested with Python 3.12.

```powershell
python manage.py info
python manage.py restore --archive downloads/JAAD_fusion_results.zip
python manage.py restore --archive downloads/PIE_pose_results.zip
```

The helper checks the ZIP hash, constrains extraction paths, and verifies every saved member checksum. It restores to:

```text
artifacts/
  jaad-fusion/
    inputs/
    scene/
    training/
    report/
    demos/
    metadata/
  pie-pose/
    data/
    metadata/
    summary/
```

Recovered artifacts are ignored by Git. Repeating recovery verifies matching existing files without overwriting them. Move an older restored directory aside before restoring a different archive version.

With GitHub CLI installed and signed in, downloading and recovery can be combined:

```powershell
python manage.py download --kind jaad
python manage.py download --kind pie
```

## Install dependencies for model execution

Archive inspection and recovery use only Python's standard library. Inference verification, replay, and training need dependencies:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS/Linux use `python3 -m venv .venv` and substitute `.venv/bin/python` for the Windows Python path.

The actual local package versions are in [tested_environment.json](../metadata/tested_environment.json). Regenerating frozen visual features additionally requires `fusion/requirements-scene.txt`; using the already saved features does not.

## Verify the saved experiment

```powershell
.\.venv\Scripts\python.exe manage.py verify
```

This checks feature identity, ranges, frame rates, extractor hashes, and all 206 evaluated window predictions against the saved scores. It also checks that all evaluated windows precede the decision point.

File integrity and inference agreement do not establish that the small test set is a finalized team-wide benchmark.

## Run replay

Restore the JAAD artifacts and locate your original `JAAD_clips` directory:

```powershell
.\.venv\Scripts\python.exe manage.py demo --video 0085 --videos "D:\Datasets\JAAD_clips"
```

- Other prepared IDs: `0313`, `0008`, `0237`; the example pedestrian is selected automatically.
- Space pauses/resumes; Q or Esc exits.
- Add `--save` to export an additional replay using a new filename.
- Cached visual features feed three saved Transformers; the crossing scores are calculated during replay.

PowerShell shortcut:

```powershell
.\scripts\RunDemo.ps1 -Video 0085 -Videos "D:\Datasets\JAAD_clips"
```

An ignored `settings.local.json` may store the source-video path on the current machine. On another machine, provide your own path with `--videos`.

## Repeat fusion training

Use the saved numeric features without rerunning upstream encoders or using a GPU:

```powershell
.\.venv\Scripts\python.exe manage.py train --output artifacts/retrained-jaad
```

This repeats the five input comparisons with the original split, ten-sample windows, five-frame spacing, three seeds, and validation early stopping. The output must be a new empty directory; original results remain preserved.

## Render other examples

Select an eligible held-out track and specify its video and pedestrian IDs. Generate exact-frame spatial replay maps with `fusion.cache_demo_scene`, then render with `fusion.demo`.

The saved `scene/demo_maps_fullfps/jobs.json` in the JAAD artifact archive demonstrates the required fields: IDs, first/last original frames, and source-video checksum.

Additional demos do not require retraining Fusion. Preserve selection criteria and actual errors; demo selection is separate from whole-test evaluation.

## Restore or reproduce the expanded evaluation

The supplemental [evaluation-expansion Release](https://github.com/ZhangCZ03/pedestrian-intention-fusion/releases/tag/evaluation-expansion-2026-11-29) contains `JAAD_expanded_evaluation.zip`. It supplements the original JAAD artifacts, which remain unchanged.

```powershell
python manage.py download --kind expanded
```

Alternatively, download the ZIP and use `python manage.py restore --archive downloads/JAAD_expanded_evaluation.zip`. It restores to `artifacts/jaad-expanded-evaluation/` with the plan, all 15 short-window checkpoints, per-window predictions, matched-endpoint checks, reports, figures, and checksums.

To reproduce the fixed protocol in a fresh directory after restoring the base JAAD artifacts:

```powershell
python manage.py expand --prepare-only --output artifacts/expanded-reproduction
python manage.py expand --output artifacts/expanded-reproduction
```

The first command records coverage and hashes before training. The second trains five input controls with three seeds and five-sample pre-decision windows, runs frozen original-model all-frame diagnostics, checks original-score agreement, verifies new checkpoints, and writes the report. It uses the original split and does not retune against test results.

This is a window-length/coverage sensitivity study, not a claim that the same ten-sample predictor was simply evaluated on more early tracks. See [the expanded report](EXPANDED_EVALUATION.md) for the observed limitations.

## Recover the complete PIE Fusion experiment

The separate [PIE Fusion Release](https://github.com/ZhangCZ03/pedestrian-intention-fusion/releases/tag/pie-fusion-2026-11-29) contains `PIE_fusion_results.zip`, with 437 checksummed members. This is different from the earlier body-pose-only `PIE_pose_results.zip`.

```powershell
python manage.py download --kind pie-fusion
python manage.py verify-pie
```

For a manual download:

```powershell
python manage.py restore --archive downloads/PIE_fusion_results.zip
```

Files restore to `artifacts/pie-fusion/`. The standalone `manage_pie.py` there supports inspection, integrity checks, replay, and retraining:

```powershell
python artifacts/pie-fusion/manage_pie.py verify
python artifacts/pie-fusion/manage_pie.py train --output artifacts/retrained-pie --device cuda:0
python artifacts/pie-fusion/manage_pie.py demo --clip 1 --videos "D:\Datasets\PIE_clips" --output replay.mp4
```

Integrity checks require only Python 3.11+. Model execution requires the saved dependencies. CUDA training was performed on an L40S; checkpoints are stored as portable CPU tensors. Source videos are required to render new replays, while saved MP4s and cached-feature training need none. Never overwrite a saved experiment with a new training run.

The archive's original publication flags describe its local creation state. It remains byte-identical to the locally verified result; later upload status is tracked in `results/pie/publication.json`.
