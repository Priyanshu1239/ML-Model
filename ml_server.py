from flask import Flask, request, jsonify
import joblib
import numpy as np

# Load your saved model and encoders
clf = joblib.load("career_recommendation_model.pkl")
mlb = joblib.load("interest_mlb.pkl")
y_encoder = joblib.load("job_label_encoder.pkl")

app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    interests = data['interests']
    education = data['education']

    # transform interests
    interest_vector = mlb.transform([interests])

    # transform education
    edu_onehot = [0, 0, 0]
    if education == "10th pass":
        edu_onehot[0] = 1
    elif education == "12th pass":
        edu_onehot[1] = 1
    else:
        edu_onehot[2] = 1

    # combine features
    input_vector = np.concatenate([interest_vector[0], edu_onehot]).reshape(1, -1)

    pred = clf.predict(input_vector)[0]
    job = y_encoder.inverse_transform([pred])[0]

    return jsonify({
        "recommended_job": job
    })

if __name__ == '__main__':
    app.run(port=8000, debug=True)
