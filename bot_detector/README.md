# Mouse-Based Bot Detection System

A production-grade mouse behavioral bot detection system using a multi-layered cascade ensemble: Rules -> XGBoost -> Transformer.

## Architecture

```text
+----------------+      +-------------------+      +------------------+
|  Browser SDK   | ---> |   Feature Engine  | ---> |   Rule fast-path |
| (mouse_sdk.js) |      |   (extractor.py)  |      |   (rule_engine.py)|
+----------------+      +---------+---------+      +--------+---------+
                                  |                         |
                                  v                         v
                        +---------+---------+      +--------+---------+
                        |  XGBoost Kinematic| <--- |   ML Confidence  |
                        |     Classifier    |      |      Check       |
                        +---------+---------+      +--------+---------+
                                  |                         |
                                  v                         v
                        +---------+---------+      +--------+---------+
                        |   Transformer     |      |  Decision Engine |
                        | Sequence Model    | ---> |  (engine.py)     |
                        +-------------------+      +------------------+
```

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Initialize the system (generate data and train models):
   ```bash
   # From the project root
   python3 bot_detector/data/dataset_builder.py
   python3 bot_detector/models/train_xgboost.py
   python3 bot_detector/models/train_transformer.py
   ```

## Usage

### Running the API Server
```bash
uvicorn bot_detector.api.main:app --host 0.0.0.0 --port 8000
```

### Running Tests
```bash
pytest bot_detector/tests/end_to_end_test.py -v
```

## API Endpoints

- `POST /v1/score`: Score a session. Expects a list of mouse events.
- `GET /v1/health`: Check system status.
- `GET /v1/stats`: View decision distribution (block, pass, challenge).

## Bot Archetypes
- **Naive**: Constant velocity and timing.
- **Bezier**: Smooth curve with realistic speed profile but mathematical precision.
- **Jittered**: Straight line with Gaussian noise.
- **Replay**: Replayed human sessions with slight scaling and offsets.

## Decision thresholds
- `score >= 0.90`: Block
- `score >= 0.65`: Challenge (Invisible Token, Puzzle, or Hard Captcha)
- `score >= 0.40`: Flag (Log for review)
- `score < 0.40`: Pass
