
import hashlib
from io import BytesIO
from pathlib import Path

import pandas as pd


# Folder where uploaded datasets will be saved
UPLOAD_FOLDER = Path("uploaded_data")


def process_uploaded_dataset(uploaded_file):

    # Read the uploaded CSV file
    file_bytes = uploaded_file.getvalue()

    if not file_bytes:
        raise ValueError("The uploaded CSV file is empty.")

    try:
        df = pd.read_csv(BytesIO(file_bytes))
    except Exception:
        raise ValueError("Unable to read the file. Please upload a valid CSV.")

    # Check required columns
    required_columns = ["question", "answer"]

    if not all(column in df.columns for column in required_columns):
        raise ValueError(
            "CSV must contain 'question' and 'answer' columns."
        )

    # Keep only the required columns
    df = df[required_columns].copy()

    # Remove missing values
    df = df.dropna(subset=required_columns)

    # Remove extra spaces
    df["question"] = df["question"].astype(str).str.strip()
    df["answer"] = df["answer"].astype(str).str.strip()

    # Remove empty records
    df = df[
        (df["question"] != "") &
        (df["answer"] != "")
    ]

    # Remove duplicate records
    df = df.drop_duplicates()

    if df.empty:
        raise ValueError("No valid question-answer records found.")

    # Create a unique ID for this dataset
    dataset_id = hashlib.sha256(file_bytes).hexdigest()[:12]

    # Create upload folder if it does not exist
    UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

    # Save the uploaded dataset separately
    file_path = UPLOAD_FOLDER / f"dataset_{dataset_id}.csv"
    df.to_csv(file_path, index=False)

    # Convert rows into documents
    documents = []

    for _, row in df.iterrows():

        document = (
            f"Question: {row['question']}\n\n"
            f"Answer: {row['answer']}"
        )

        documents.append(document)

    return {
        "dataset_id": dataset_id,
        "file_path": str(file_path),
        "total_records": len(documents),
        "documents": documents
    }
