import pandas as pd
import ast
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load the dataset
df = pd.read_csv("smart_career_guidance_dataset_enhanced.csv")

# Parse the string lists to actual Python lists
df["interests"] = df["interests"].apply(lambda x: ast.literal_eval(x))

# Multi-hot encode interests
mlb = MultiLabelBinarizer()
interest_features = mlb.fit_transform(df["interests"])
interest_df = pd.DataFrame(interest_features, columns=mlb.classes_)

# One-hot encode education
edu_encoded = pd.get_dummies(df["education"], prefix="education")

# Label encode the target
y_encoder = LabelEncoder()
y = y_encoder.fit_transform(df["recommended_job"])

# Combine features
X = pd.concat([interest_df, edu_encoded], axis=1)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train RandomForest Classifier
clf = RandomForestClassifier()
clf.fit(X_train, y_train)

# Evaluate
print("Train Accuracy:", clf.score(X_train, y_train))
print("Test Accuracy:", clf.score(X_test, y_test))

# Save the model and encoders
joblib.dump(clf, "career_recommendation_model.pkl")
joblib.dump(mlb, "interest_mlb.pkl")
joblib.dump(y_encoder, "job_label_encoder.pkl")

print("✅ Model and encoders saved!")
