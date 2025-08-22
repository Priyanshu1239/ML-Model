# Career Recommendation ML Model

A machine learning model for career recommendations based on user interests and education level.

## Features

- Flask-based REST API server
- Machine learning model for career recommendations
- Multi-label binarizer for interest processing
- Label encoder for job title predictions

## Setup

1. Install dependencies:
```bash
pip install flask joblib numpy scikit-learn
```

2. Run the server:
```bash
python ml_server.py
```

## API Usage

Send a POST request to `/predict` with JSON data:

```json
{
  "interests": ["programming", "technology", "problem solving"],
  "education": "12th pass"
}
```

## Files

- `ml_server.py` - Flask API server
- `train_model.py` - Model training script
- `career_recommendation_model.pkl` - Trained ML model
- `interest_mlb.pkl` - Multi-label binarizer for interests
- `job_label_encoder.pkl` - Label encoder for job titles
- `smart_career_guidance_dataset_enhanced.csv` - Training dataset
