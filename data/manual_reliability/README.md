# Manual reliability image set

Put only manually collected, labeled images in `images/`; this directory is
git-ignored so the images stay local. Keep this set separate from
`data/raw/deepguard-full` and do not add its images to the benchmark split.

Edit `labels.csv` with one row per image:

```csv
filename,actual_label,manipulation_category
face_morph_01.jpg,FAKE,face_morph
portrait_real_01.png,REAL,
```

`filename` is relative to `images/` and may include subdirectories.
`actual_label` must be `REAL` or `FAKE`. Leave the category blank when unknown;
otherwise record the specific known type (for example `face_swap`,
`face_morph`, or `ai_generated_face`). Do not treat these categories as
interchangeable.

Run from the project root:

```powershell
.\.venv\Scripts\python.exe -m ml.evaluation.reliability_analysis
```

Reports are written to `results/manual_reliability/`. This evaluation uses
the current checkpoint without modifying it or the DeepGuard test split.
False-negative Grad-CAMs are saved in `incorrect_gradcam/`. The artifact audit
compares simple image-domain features against the existing DeepGuard test
images; it is a diagnostic proxy, not causal evidence of model behavior.
