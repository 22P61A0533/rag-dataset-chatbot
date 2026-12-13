
from pathlib import Path
import pandas as pd

FALLBACK = "I could not find this information in the provided dataset."

UNSUPPORTED_QUESTIONS = [
    "What is the capital of Japan?",
    "Who won the 2022 FIFA World Cup?",
    "How many moons does Mars have?",
    "What is the current weather in Tokyo?",
    "What is the price of Bitcoin today?"
]


def get_evaluation_questions(dataset_mode, dataset_id=None):

    if dataset_mode == "Original College FAQ":
        file_path = Path("data/college_faq.csv")
    else:
        if not dataset_id:
            raise ValueError("Please upload a dataset first.")

        file_path = Path("uploaded_data") / f"dataset_{dataset_id}.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)

    required_columns = ["question", "answer"]

    if not all(column in df.columns for column in required_columns):
        raise ValueError("Dataset must contain question and answer columns.")

    df = df.dropna(subset=required_columns)
    df = df.drop_duplicates(subset=["question"])

    if df.empty:
        raise ValueError("No valid records found in the dataset.")

    supported_tests = []

    for _, row in df.head(5).iterrows():
        supported_tests.append({
            "question": str(row["question"]),
            "expected": str(row["answer"]),
            "expected_question": str(row["question"]),
            "expected_behavior": "answer"
        })

    unsupported_tests = []

    for question in UNSUPPORTED_QUESTIONS:
        unsupported_tests.append({
            "question": question,
            "expected": FALLBACK,
            "expected_question": None,
            "expected_behavior": "fallback"
        })

    return supported_tests + unsupported_tests
