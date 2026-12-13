
import pandas as pd


def load_documents():

    # Load the dataset
    df = pd.read_csv("data/college_faq.csv")

    # Remove missing and duplicate records
    df = df.dropna(subset=["question", "answer"])
    df = df.drop_duplicates()

    # Convert rows into documents
    documents = []

    for index, row in df.iterrows():

        document = f"""
Question: {row['question']}

Answer: {row['answer']}
"""

        documents.append(document.strip())

    return documents


if __name__ == "__main__":

    documents = load_documents()

    print("Total documents:", len(documents))
    print("\nFirst document:")
    print(documents[0])
