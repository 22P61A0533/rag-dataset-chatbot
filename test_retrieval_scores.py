import sys
import io
import contextlib
import pandas as pd

sys.path.insert(0, "src")

from retrieval import retrieve_documents

df = pd.read_csv("data/college_faq.csv")

questions = list(df["question"].head(5))

questions.append(
    "Where do I get a pass for Metro Transit? How much does it cost? Are there special arrangements for students with disabilities? Where can I find transit schedules and route maps?"
)

questions.append("What is the current weather in Tokyo?")

for question in questions:
    with contextlib.redirect_stdout(io.StringIO()):
        result = retrieve_documents(question, top_k=1)

    score = float(result["hybrid_scores"][0][0])

    print(round(score, 4), "|", question)
