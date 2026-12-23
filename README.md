# Real-Time Sign Language Recognition

A webcam-based sign-language recognition system using MediaPipe Holistic, landmark normalization, sequence classification, FastAPI and WebSocket communication.

## 1. Quick Start

**Requirements:** Python 3.10 or 3.11.

### Windows PowerShell setup

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH="src"
uvicorn sign_language.server:app --host 127.0.0.1 --port 8000
```

Open the application:

- Website: http://127.0.0.1:8000
- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

**Important:** The included model is a demonstration model trained on a small dataset. Its predictions are not reliable and require further dataset collection and model training.

---

## 2. Project Team Responsibilities

| Member | Responsibility |
|---|---|
| Member 1 | Data collection and MediaPipe landmark extraction |
| Member 2 | AI model training and evaluation |
| Member 3 | Backend development, real-time prediction and API integration |
| Member 4 | Website frontend and documentation |

---

# Member 1 – Data Collection and Landmark Extraction

## 3. Overview

This module collects sign-language data and extracts hand and body landmarks using MediaPipe Holistic.

The extracted landmark coordinates are normalized and converted into numerical feature vectors for model training.

## 4. Technologies Used

- Python 3.10 / 3.11
- MediaPipe Holistic
- OpenCV
- NumPy
- Pytest

## 5. Landmark Feature Structure

| Landmark | Features |
|---|---:|
| Left hand | 63 |
| Right hand | 63 |
| Pose | 132 |
| **Total** | **258** |

Each frame produces a feature vector containing 258 values.

## 6. Data Normalization

The normalization process includes:

- Centering hand coordinates relative to the wrist.
- Scaling coordinates using shoulder distance.
- Centering pose coordinates relative to the shoulder midpoint.
- Preserving pose visibility values.

The normalized feature vector contains 258 values and uses the `float32` data type.

## 7. Dataset Collection

Each collected sample contains:

- 30 consecutive frames.
- 258 features per frame.
- NumPy `.npy` file format.
- Normalized landmark features.

**Expected sample shape:** `(30, 258)`

### How to collect data

```powershell
$env:PYTHONPATH="src"
python -m sign_language.dataset_collector --label HELLO
```

Follow the webcam instructions to record and save samples.

Collected files are stored under:

```text
data/dataset/HELLO/
```

Example:

```text
sample_001.npy
sample_002.npy
sample_003.npy
```

### Verify a dataset sample

```python
import numpy as np

data = np.load("data/dataset/HELLO/sample_001.npy")
print(data.shape)
```

Expected output:

```text
(30, 258)
```

---

# Member 2 – AI Model Training and Evaluation

## 8. Overview

The model-training module uses normalized landmark sequences to train a sign-language classification model.

The project supports sequence-model training approaches such as:

- GRU
- LSTM
- CNN1D
- Transformer

### Training command

```powershell
$env:PYTHONPATH="src"
python -m sign_language.train_sequence_model --out-dir models/gru_v2
```

Other available training modules include:

```text
train_lstm
train_cnn1d
train_transformer
```

### Dataset recommendations

- Aim for 40–60 or more independent samples per sign.
- Include recordings from at least three different people.
- Collect a variety of hand positions and signing styles.
- Include at least 20 signs for a larger recognition vocabulary.
- Evaluate using independent recordings.

### Using a newly trained model

```powershell
$env:MODEL_DIR="models/gru_v2"
```

The saved model architecture, weights and labels must be compatible with the inference module.

**Note:** Existing model files and reports may predate recent code changes. Retrain and update evaluation reports before treating the results as final.

---

# Member 3 – Backend Development, Real-Time Prediction and API Integration

## 9. Overview

The backend connects the trained sign-language recognition model with the website.

FastAPI handles HTTP requests and WebSocket communication. MediaPipe extracts landmarks from incoming webcam frames, and the prediction module processes normalized landmark sequences.

The backend also manages sentence construction, prediction responses and communication with the frontend.

## 10. Technologies Used

- Python 3.10 / 3.11
- FastAPI
- Uvicorn
- OpenCV
- MediaPipe Holistic
- NumPy
- TensorFlow / Keras
- WebSocket

## 11. Backend Workflow

1. The frontend captures webcam frames.
2. Frames are sent to the backend through a WebSocket connection.
3. The backend decodes the incoming JPEG image.
4. MediaPipe Holistic extracts hand and pose landmarks.
5. Landmark features are normalized into a 258-feature vector.
6. A sequence of 30 frames is maintained for prediction.
7. The trained model generates a predicted sign and confidence.
8. Prediction smoothing helps stabilize the output.
9. The sentence builder updates the recognized sentence.
10. The backend sends the prediction and sentence to the frontend.

## 12. REST API Endpoints

### GET `/health`

Checks whether the backend and model are loaded.

Example:

```http
GET /health
```

Example response:

```json
{
  "status": "ok",
  "model": "gru_v1",
  "labels": ["HELLO", "HELP", "THANKS", "YES"]
}
```

### POST `/predict`

Accepts a sequence of 30 frames, with 258 features per frame.

Example request structure:

```json
{
  "frames": [
    [0.0, 0.0, 0.0]
  ]
}
```

The example above is abbreviated. A valid request must contain exactly 30 frames, each with 258 finite numerical values.

Example response:

```json
{
  "word": "HELLO",
  "confidence": 0.86
}
```

The actual prediction and confidence depend on the loaded model and input sequence.

Invalid input dimensions or non-finite values are rejected with HTTP 422.

## 13. WebSocket API

### Endpoint

```text
/ws
```

The WebSocket endpoint supports real-time webcam communication.

**Incoming messages:**

- Binary JPEG image frames from the webcam.
- Text message `clear` to reset the current sentence.

**Outgoing prediction response:**

```json
{
  "word": "HELLO",
  "confidence": 0.86,
  "sentence": "HELLO"
}
```

The values shown are illustrative.

The backend handles invalid image frames and returns an error response rather than processing invalid image data.

## 14. Sentence Building

The prediction module manages:

- Sliding-window sequence processing.
- Prediction smoothing using recent votes.
- Confidence thresholding.
- Prevention of consecutive duplicate words.
- Sentence accumulation.
- Sentence clearing.

The sentence can be reset using the Clear functionality.

## 15. Frontend Integration

The backend serves the website from the root endpoint:

```text
GET /
```

The frontend communicates with the backend using WebSocket messages.

The website provides:

- Live webcam input.
- Predicted sign display.
- Confidence display.
- Sentence display.
- Clear functionality.
- Speak functionality using browser speech synthesis.

Webcam access requires HTTPS on deployed websites. Localhost is also supported by browsers.

## 16. Backend Testing

The following backend functionality has been tested:

- FastAPI server startup and model loading.
- Health endpoint response.
- REST prediction endpoint.
- Input shape validation.
- Invalid numerical input handling.
- WebSocket image-frame communication.
- Invalid JPEG handling.
- WebSocket clear command.
- Real-time webcam integration.
- Sentence-building logic.
- Clear and Speak frontend functionality.
- WebSocket reconnection.
- Prediction endpoint response latency.

**Important:** Backend integration testing does not establish model accuracy. Recognition accuracy must be evaluated separately using an independent dataset.

---

# 17. Deployment

### Docker deployment

Build the Docker image:

```bash
docker build -t sign .
```

Run the container:

```bash
docker run -p 8000:8000 sign
```

For cloud deployment, a Docker-based web service can be configured using the project repository.

Ensure the deployment platform supports WebSocket connections and that the website is served over HTTPS for webcam access.

---

# 18. Current Limitations and Future Improvements

- The demonstration dataset is small and imbalanced.
- Model predictions require further training and independent evaluation.
- More sign classes and independent recordings are required.
- Real-world testing with different users and signing styles is needed.
- Production deployment requires appropriate HTTPS and WebSocket configuration.

## 19. Conclusion

The project integrates MediaPipe landmark extraction, normalized sequence data, AI-based sign classification and a FastAPI backend to support real-time sign-language recognition.

The backend provides REST and WebSocket communication, real-time prediction integration, sentence construction and frontend interaction.

Further dataset collection, model training and evaluation are required to improve recognition reliability.