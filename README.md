
# VERITAS — Explainable Deepfake Detection System

**Detect. Explain. Verify.**

VERITAS is an explainable deepfake detection platform designed to classify facial images as REAL or FAKE using deep learning. It combines EfficientNet-B0 image classification with Grad-CAM visual explanations to help users understand which image regions influenced a prediction.

The platform provides two independently configurable detection models, a FastAPI backend, and a Next.js frontend with image detection, frame-sampled video analysis, live webcam detection, model evaluation, and prediction history.

---

## Features

- **Dual-model detection:** Independently selectable Model A and Model B.
- **Deep learning classification:** EfficientNet-B0-based binary image classification.
- **Explainable AI:** Grad-CAM visualizations showing regions influencing model predictions.
- **Model comparison:** Separate model configurations, checkpoints, thresholds, and evaluation results.
- **Evaluation dashboard:** Displays available model and experiment evaluation artifacts.
- **Prediction history:** Persistent prediction records using SQLite.
- **Interactive frontend:** Responsive interface for image uploads and prediction results.
- **Frame-sampled video analysis:** Uniformly sampled video frames are classified with the selected image model; the result does not use temporal deepfake modeling.
- **Live camera analysis:** Browser webcam and virtual-camera device selection with sampled-frame inference and no live-frame prediction-history entries.
- **Reliability analysis:** Separate workflow for examining manually labeled images and prediction errors.

---

## Technology Stack

### Frontend
- Next.js 16 (App Router)
- React 19
- TypeScript
- Tailwind CSS
- PostCSS and Autoprefixer
- Lucide React
- Fetch API and FormData

### Backend
- Python 3.11
- FastAPI
- Uvicorn
- Pydantic
- SQLite
- Starlette
- python-multipart

### Machine Learning and Explainability
- PyTorch
- Torchvision
- EfficientNet-B0
- OpenCV
- Grad-CAM
- NumPy
- Scikit-learn

---

## Project Architecture

```text
User
 |
 v
Next.js Frontend
 |
 | Image Upload / Model Selection
 v
FastAPI Backend
 |
 v
Model Selection Service
 |
 +-----------------------+
 |                       |
 v                       v
Model A                Model B
DeepGuard              DeepGuard + DF40
Baseline               Combined Model
 |                       |
 +-----------+-----------+
             |
             v
      Image Preprocessing
             |
             v
      EfficientNet-B0
             |
             v
      REAL / FAKE Prediction
             |
       +-----+------+
       |            |
       v            v
  Prediction     Grad-CAM
  Probabilities  Explanation
       |            |
       +-----+------+
             |
             v
       API Response
             |
       +-----+------+
       |            |
       v            v
    Frontend     SQLite
    Results      History
```

---

## Repository Structure

```text
VERITAS/
|
|-- backend/          # FastAPI application and services
|-- frontend/         # Next.js web application
|-- ml/               # Training, evaluation and ML utilities
|-- configs/          # Independent model configurations
|-- checkpoints/      # Model A and Model B checkpoints
|-- models/           # Model-related configuration and files
|-- data/
|   |-- audit/        # Dataset audit and provenance records
|   |-- splits/       # Dataset split manifests and summaries
|   |-- raw/          # Local raw datasets (excluded from Git)
|   |-- processed/    # Local processed data
|   |-- manual_reliability/
|
|-- results/          # Selected evaluation artifacts
|-- docs/             # Project documentation
|
|-- .gitattributes
|-- .gitignore
|-- README.md
```

Model checkpoints are managed through Git LFS. Raw dataset images, local databases, generated prediction records, and environment files are excluded from version control.

---

## Models

VERITAS maintains two independent EfficientNet-B0 model configurations.

### Model A — DeepGuard Baseline

| Property | Configuration |
|---|---|
| Architecture | EfficientNet-B0 |
| Training dataset | DeepGuard |
| Input size | 224 × 224 |
| Class mapping | REAL = 0, FAKE = 1 |
| Decision threshold | 0.5 |
| Best epoch | 1 |
| Checkpoint | `checkpoints/best_model.pt` |
| Configuration | `configs/model_a_config.json` |

### Model B — Combined Dataset Model

| Property | Configuration |
|---|---|
| Architecture | EfficientNet-B0 |
| Training dataset | Combined DeepGuard + DF40 |
| Input size | 224 × 224 |
| Class mapping | REAL = 0, FAKE = 1 |
| Decision threshold | 0.22618484497070312 |
| Best epoch | 8 |
| Checkpoint | `checkpoints/best_model_b.pt` |
| Configuration | `configs/model_b_config.json` |

Each model has its own checkpoint format, configuration, preprocessing parameters, and decision threshold. Both models are loaded independently by the backend.

---

## Dataset Information

### DeepGuard

DeepGuard was used to develop the original baseline model.

- 10,852 downloaded images.
- 5,352 paired real/fake samples.
- 148 unreferenced images excluded from the paired benchmark pending provenance.
- One manipulation method: inswapper_128.
- Identity-, pair-, and duplicate-grouped dataset splitting.

### DF40

DF40 was used alongside DeepGuard for the second model's training and evaluation experiments.

The dataset was audited for image readability, duplicates, and split overlap.

### Dataset Preparation

Dataset-related audit records and split manifests are retained in the repository where appropriate.

Raw image datasets are not included in the GitHub repository. Users must obtain datasets from their respective sources and follow the applicable licenses and usage conditions.

The Hemg dataset was not used because its reuse permission could not be verified.

---

## Evaluation Results

The following results summarize the recorded experiments for both models.

### Model A — DeepGuard Baseline

Saved held-out DeepGuard test results:

| Metric | Result |
|---|---:|
| Accuracy | 99.75% |
| Fake Precision | 99.88% |
| Fake Recall | 99.63% |
| Fake F1-score | 99.75% |
| ROC-AUC | 99.96% |
| Test Samples | 1,607 |

Decision threshold: 0.5.

### Model B — Combined DeepGuard + DF40

Recorded held-out evaluation results:

| Dataset | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| DeepGuard | 99.44% | 99.63% | 99.26% | 99.44% | 99.68% |
| DF40 | 91.52% | 99.33% | 83.59% | 90.79% | 99.10% |

Decision threshold: 0.22618484497070312.

### Model A — Additional DF40 Comparison

Separately recorded Model A DF40 experiment:

| Metric | Result |
|---|---:|
| Accuracy | 55.94% |
| Precision | 62.29% |
| Recall | 29.88% |
| F1-score | 40.39% |
| ROC-AUC | 39.61% |

### Evaluation Notes

- Model A's DeepGuard validation and test reports are saved under `results/`.
- Model B's metrics above are recorded experiment results. Its corresponding evaluation JSON reports are not currently included in `results/model_b/`.
- The DF40 comparisons are held-out, in-dataset evaluations.
- These results do not establish generalization to arbitrary unseen datasets or real-world deepfakes.

---

## Explainability with Grad-CAM

VERITAS integrates Gradient-weighted Class Activation Mapping (Grad-CAM) to provide visual explanations for image predictions.

The implementation:

1. Processes the uploaded image using the selected model's preprocessing configuration.
2. Obtains the model's classification output.
3. Computes gradients with respect to the target convolutional layer.
4. Generates a class activation heatmap.
5. Produces a visualization combining the original image, heatmap, and overlay.

The visualization helps identify regions influencing the model's classification.

Grad-CAM is an explanatory aid. It does not prove that an image is manipulated or precisely localize every forged region.

---

## Local Installation and Setup

### Prerequisites

- Python 3.11
- Node.js and npm
- Git
- Git LFS
- PyTorch-compatible hardware or CPU environment

### 1. Clone the Repository

```powershell
git lfs install
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd VERITAS
git lfs pull
```

Replace the repository URL with the actual GitHub repository URL.

### 2. Backend Setup

Create and activate a Python virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install backend dependencies:

```powershell
python -m pip install -r backend\requirements.txt
```

Start the FastAPI server:

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Backend API documentation:

```text
http://127.0.0.1:8000/docs
```

### 3. Frontend Setup

Open another terminal:

```powershell
cd frontend
npm install
```

Create the local environment file:

```powershell
Copy-Item .env.example .env.local
```

The default API configuration is:

```env
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000
```

Start the development server:

```powershell
npm run dev
```

Open:

```text
http://localhost:3000
```

---

## Application Pages

| Page | Purpose |
|---|---|
| `/` | Image upload, model selection, prediction, and Grad-CAM explanation |
| `/evaluation` | Available model and experiment evaluation results |
| `/history` | Previous prediction records and individual prediction details |

The prediction history uses a local SQLite database:

`results/prediction_history.sqlite3`

Generated prediction and Grad-CAM records are retained locally for the history interface and are excluded from Git.

The main analysis page also supports:

- Image upload and Grad-CAM with JPEG, PNG, or WebP files up to 10 MiB.
- Frame-sampled video upload with MP4, MOV, AVI, or WebM files up to 100 MiB and a maximum of 300 seconds.
- Live browser webcam analysis through device enumeration and camera selection.
- OBS Virtual Camera and other virtual cameras exposed by the browser, subject to browser and operating-system camera permissions.

### API Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Backend and loaded checkpoint status |
| `GET /api/model-info` | Model A and Model B metadata |
| `GET /api/evaluation` | Available evaluation artifacts |
| `POST /api/predict` | Image classification and image Grad-CAM |
| `POST /api/predict-video` | Uniform frame sampling and frame-based video assessment |
| `POST /api/predict-frame` | One live-camera JPEG frame; not stored in prediction history |
| `GET /api/history` | Search and paginate prediction history |
| `DELETE /api/history` | Clear prediction history |

Live-camera frames are sent for transient inference only and are not saved as prediction-history records.

---

## Reliability Analysis

VERITAS includes a separate reliability analysis workflow for manually labeled images.

The workflow supports:

- Per-image prediction analysis.
- Confusion matrix and classification report.
- False-positive and false-negative analysis.
- Precision, recall, F1-score, and ROC-AUC.
- Category-level error analysis.
- Threshold comparisons from 0.1 to 0.9.
- Grad-CAM visualizations for incorrect predictions.

Manually collected images are kept separate from the benchmark test sets. Results from this workflow should not be presented as unbiased benchmark performance.

See `data/manual_reliability/README.md` for the expected image and label format.

---

## Limitations

- Performance depends on the training datasets and manipulation methods represented in them.
- In-dataset evaluation does not establish cross-dataset or real-world generalization.
- Performance may change with unseen manipulation methods, image compression, and source distributions.
- Grad-CAM explanations do not guarantee precise manipulation localization.
- The Model B evaluation JSON artifacts are not currently included in the repository.
- The Hemg dataset was excluded pending verified reuse permission.
- Manual reliability metrics require an independently labeled image collection.
- Video assessment currently applies image-model inference to uniformly sampled frames. It does not model temporal inconsistencies and must not be described as temporal deepfake detection.
- The median-frame-fake-probability video aggregation has not been validated with labelled video data. Its aggregation validity remains an outstanding validation task.
- Live-camera inference has no prediction-history entry and no Grad-CAM output; it reports each sampled frame independently.

---

## Project Validation

Previously completed local validation includes:

- Backend Python tests: 16 passed.
- Frontend TypeScript typecheck: passed.
- Frontend production build: passed.
- npm audit: 0 vulnerabilities reported.
- CPU-only inference and explanation generation: passed.
- Local application integration and prediction workflow: verified.

These checks describe the local development validation and do not imply external deployment or production certification.

---

## License and Dataset Usage

Dataset availability does not automatically grant permission for redistribution or commercial use.

Refer to the individual dataset sources and their licenses before downloading, modifying, or redistributing dataset contents.

Project licensing and third-party dataset attribution should be reviewed before public release.
