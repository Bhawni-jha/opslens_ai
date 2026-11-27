
import joblib
from pathlib import Path

if __package__:
    from .inference import predict_incident as run_prediction
else:
    from inference import predict_incident as run_prediction

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "opslens_v2.pkl"

print("Loading OpsLens AI model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")


def predict_incident(incident_text):
    prediction = run_prediction(model, incident_text)

    return {
        "priority": prediction["priority"].lower(),
        "confidence": round(prediction["confidence"] * 100, 2),
        "probabilities": {
            priority.lower(): round(probability * 100, 2)
            for priority, probability in prediction["probabilities"].items()
        }
    }


if __name__ == "__main__":

    sample_incident = """
    The company server is down.
    Employees cannot access the application.
    This issue is affecting all users.
    """

    result = predict_incident(sample_incident)

    print("\n========== PREDICTION RESULT ==========")

    print("Incident:", sample_incident)
    print("Predicted Priority:", result["priority"].upper())
    print("Confidence:", str(result["confidence"]) + "%")

    print("\nClass Probabilities:")

    for priority, probability in result["probabilities"].items():
        print(priority.upper(), ":", str(probability) + "%")
