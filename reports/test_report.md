# RAG-Based Dataset Chatbot - Test Report

## 1. Project Information

- Dataset: College FAQ Dataset
- Total Records: 250
- Embedding Model: all-MiniLM-L6-v2
- Vector Database: ChromaDB
- Retrieval: Hybrid Retrieval (Semantic Search + TF-IDF)
- LLM: openai/gpt-oss-20b through Groq API
- User Interface: Streamlit

## 2. Test Cases

| No. | Test Question | Expected Result | Observed Result | Programmatic Status | Manual Verification |
|---|---|---|---|---|---|
| 1 | How can students get a bus pass? | Bus pass details from the dataset | Chatbot returned an answer | Passed | Not verified |
| 2 | How do students pay for their accommodation? | Residence payment details | Chatbot returned an answer | Passed | Not verified |
| 3 | Where can I find bus schedules and route maps? | Transit information | Chatbot returned an answer | Passed | Not verified |
| 4 | Can full-time students travel by bus for free? | U-Pass information | Chatbot returned an answer | Passed | Not verified |
| 5 | What is the deadline to confirm a residence space? | Residence confirmation details | Chatbot returned an answer | Passed | Not verified |
| 6 | What is the admission fee for international students? | Exact fallback message | Exact fallback returned | Passed | Not applicable |
| 7 | What is the university's hostel admission deadline for 2027? | Exact fallback message | Exact fallback returned | Passed | Not applicable |
| 8 | What is the salary of a student working at the university? | Exact fallback message | Exact fallback returned | Passed | Not applicable |
| 9 | How can I access the Husky Patrol service? | Husky Patrol information | Chatbot returned an answer | Passed | Not verified |
| 10 | Does the university guarantee parking spaces for all students? | Parking information | Chatbot returned an answer | Passed | Not verified |

## 3. Evaluation Criteria

- The chatbot should retrieve relevant records from the provided dataset.
- Answers should use only the retrieved context.
- Unsupported questions should return the exact fallback message:

  `I could not find this information in the provided dataset.`

- Retrieved source records should be relevant to the user's question.
- Generated answers should be manually compared with the original dataset to confirm factual correctness.

## 4. Test Summary

- Total Test Cases: 10
- Programmatic Tests Passed: 10
- Programmatic Tests Failed: 0
- Observed Programmatic Pass Rate: 100%
- Manual Answer Verification: Not completed

**Note:** The 100% pass rate represents the observed programmatic test results. It does not establish that every generated answer is factually correct or fully supported by the original dataset.

## 5. Conclusion

The RAG-based chatbot was tested with factual, paraphrased, and unsupported questions.

In the observed tests, the chatbot returned responses for supported questions and the required fallback message for unsupported questions.

The programmatic tests passed. However, the generated answers have not yet been manually compared with the original dataset. Therefore, factual correctness and grounding of every generated answer remain to be verified.