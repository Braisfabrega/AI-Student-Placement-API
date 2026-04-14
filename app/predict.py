#!/usr/bin/env python3
"""
Script de predicció per línia de comandes - Student Placement

Exemple d'ús:
    python -m app.predict --model models/model_v1.pkl \
        --input '{"age": 21, "gender": 1, "degree": 0, "branch": 3, "cgpa": 7.5,
                  "internships": 1, "projects": 3, "coding_skills": 7,
                  "communication_skills": 6, "aptitude_test_score": 72,
                  "soft_skills_rating": 7, "certifications": 2, "backlogs": 0}'

Codificació:
  gender:  Female=0, Male=1
  degree:  B.Tech=0, BCA=1, MCA=2, B.Sc=3
  branch:  ECE=0, ME=1, Civil=2, CSE=3, IT=4
"""

import argparse
import json
import joblib
import pandas as pd

FEATURE_NAMES = [
    'age', 'gender', 'degree', 'branch', 'cgpa', 'internships', 'projects',
    'coding_skills', 'communication_skills', 'aptitude_test_score',
    'soft_skills_rating', 'certifications', 'backlogs',
]


def load_model(model_path: str):
    """Carrega el model i scaler serialitzats."""
    artifacts = joblib.load(model_path)
    return artifacts['model'], artifacts['scaler']


def make_prediction(model, scaler, features_dict: dict):
    """Fa una predicció amb el model (aplicant scaling)."""
    X = pd.DataFrame([features_dict])[FEATURE_NAMES]
    X_scaled = scaler.transform(X)
    prediction = model.predict(X_scaled)[0]
    probability = None
    if hasattr(model, 'predict_proba'):
        probability = model.predict_proba(X_scaled)[0]
    return prediction, probability


def main():
    parser = argparse.ArgumentParser(description='Predir col·locació d\'estudiant')
    parser.add_argument('--model', type=str, required=True,
                        help='Path al model serialitzat (.pkl)')
    parser.add_argument('--input', type=str, required=True,
                        help='Dades de l\'estudiant en format JSON')
    args = parser.parse_args()

    print(f"Carregant model des de {args.model}...")
    model, scaler = load_model(args.model)

    try:
        student_data = json.loads(args.input)
    except json.JSONDecodeError as e:
        print(f"Error: El JSON no és vàlid - {e}")
        return

    try:
        prediction, probability = make_prediction(model, scaler, student_data)
    except KeyError as e:
        print(f"Error: Falta el camp {e} al JSON")
        return

    print("\n" + "=" * 50)
    print("RESULTAT DE LA PREDICCIÓ")
    print("=" * 50)
    print(f"Predicció: {prediction}")
    if probability is not None:
        print(f"Probabilitat Not Placed: {probability[0]:.2%}")
        print(f"Probabilitat Placed:     {probability[1]:.2%}")
    if prediction == 1:
        print("\n✓ L'estudiant serà col·locat (Placed)")
    else:
        print("\n✗ L'estudiant no serà col·locat (Not Placed)")
    print("=" * 50)


if __name__ == "__main__":
    main()
