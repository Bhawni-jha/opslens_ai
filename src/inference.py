LOW_PRIORITY_THRESHOLD = 0.35


def predict_incident(model, incident_text):
    if not isinstance(incident_text, str) or not incident_text.strip():
        raise ValueError("Please enter a valid incident description.")

    probabilities = model.predict_proba([incident_text.strip()])[0]
    classes = model.classes_
    low_index = next(
        (index for index, label in enumerate(classes)
         if str(label).strip().lower() == "low"),
        None
    )

    if low_index is None or len(classes) == 1:
        predicted_index = int(probabilities.argmax())
    else:
        non_low_indices = [
            index for index in range(len(classes)) if index != low_index
        ]
        predicted_index = (
            low_index
            if probabilities[low_index] >= LOW_PRIORITY_THRESHOLD
            else max(non_low_indices, key=lambda index: probabilities[index])
        )

    return {
        "priority": str(classes[predicted_index]).upper(),
        "confidence": float(probabilities[predicted_index]),
        "probabilities": {
            str(class_name).upper(): float(probability)
            for class_name, probability in zip(classes, probabilities)
        }
    }
