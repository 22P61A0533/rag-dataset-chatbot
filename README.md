# RAG-Based Dataset Chatbot

## 1. Project Overview

This project is a Retrieval-Augmented Generation (RAG) chatbot that answers user questions using information from a provided dataset.

Instead of relying only on the language model's pre-trained knowledge, the chatbot retrieves relevant information from the dataset and generates answers using the retrieved context.

The application supports:
- Original college FAQ dataset.
- Uploading custom CSV datasets.
- Multiple LLM model selection.
- Source document display and similarity scores.
- Chat history.
- A separate evaluation page.

If the requested information is not available in the dataset, the chatbot returns the exact fallback message:

`I could not find this information in the provided dataset.`

## 2. Technologies Used

- Python
- Pandas
- NumPy
- Sentence Transformers
- ChromaDB
- Scikit-learn
- Groq API
- GPT-OSS 20B
- GPT-OSS 120B
- Streamlit

## 3. Project Architecture

1. Load the FAQ dataset.
2. Clean missing and duplicate records.
3. Convert dataset rows into documents.
4. Generate embeddings using Sentence Transformers.
5. Store documents and embeddings in ChromaDB.
6. Retrieve relevant documents using hybrid retrieval.
7. Check whether the retrieved context supports the user's question.
8. Generate an answer using the selected LLM.
9. Display the answer, source documents and similarity scores through Streamlit.

For uploaded datasets, the application processes the CSV, creates a separate vector collection and retrieves information from that dataset.

## 4. Dataset

### Original Dataset

- Dataset file: `college_faq.csv`
- Total records: 250
- Columns: `question` and `answer`
- Format: CSV

### Custom Dataset Upload

Users can upload their own CSV files.

The CSV must contain these two columns:

- `question`
- `answer`

The application removes missing, empty and duplicate records before processing the uploaded dataset.

Each uploaded dataset is stored in its own ChromaDB collection.

## 5. Project Structure

```text
rag_dataset_chatbot/
|
|-- data/
|   |-- college_faq.csv
|
|-- src/
|   |-- data_loader.py
|   |-- document_processor.py
|   |-- embedding.py
|   |-- vector_store.py
|   |-- retrieval.py
|   |-- llm_test.py
|   |-- chatbot.py
|   |-- app.py
|   |-- dataset_manager.py
|   |-- uploaded_dataset_store.py
|   |-- uploaded_retrieval.py
|   |-- uploaded_dataset_chatbot.py
|   |-- evaluation.py
|   |-- evaluation_runner.py
|
|-- uploaded_data/
|
|-- vector_db/
|
|-- reports/
|   |-- test_report.md
|
|-- screenshots/
|   |-- 01_home.png
|   |-- 02_supported_answer.png
|   |-- 03_unsupported_answer.png
|   |-- 04_project_structure.png
|   |-- 05_uploaded_dataset_answer.png
|   |-- 06_evaluation_page.png
|
|-- .gitignore
|-- requirements.txt
|-- README.md
```

## 6. Installation and Setup

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the project folder

```bash
cd rag_dataset_chatbot
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

### Step 4: Activate the virtual environment

For Windows PowerShell:

```powershell
venv\Scripts\Activate.ps1
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Configure the Groq API key

Create a `.env` file in the project root directory.

Add your Groq API key:

```text
GROQ_API_KEY=your_groq_api_key
```

Replace the placeholder with your actual API key.

Do not upload the `.env` file to GitHub.

### Step 7: Prepare the original vector database

Run these commands from the project root directory:

```bash
python src/data_loader.py
python src/document_processor.py
python src/embedding.py
python src/vector_store.py
```

### Step 8: Run the chatbot

```bash
streamlit run src/app.py
```

Open the local URL displayed in the terminal to access the application.

## 7. Retrieval Method

The project uses Hybrid Retrieval, combining semantic search and keyword search.

### Semantic Search

Uses Sentence Transformers with the `all-MiniLM-L6-v2` model to identify documents based on the meaning of the user's question.

### Keyword Search

Uses TF-IDF to identify important matching words between the user's question and dataset documents.

### Hybrid Score

Combines semantic and keyword similarity scores using equal weighting:

- Semantic similarity: 50%
- Keyword similarity: 50%

The documents are ranked using their combined scores, and the top relevant documents are passed to the chatbot.

A minimum relevance score is also used to avoid unnecessary LLM calls for clearly unrelated questions.

## 8. Answer Generation and Validation

- The chatbot retrieves relevant documents from ChromaDB.
- A relevance check determines whether the retrieved documents are sufficiently related to the question.
- The retrieved context is validated before answer generation.
- Groq API is used to access the selected GPT-OSS model.
- The model is instructed to answer using only the retrieved dataset context.
- Unsupported questions receive the required fallback response.
- Retrieved source documents and similarity scores are displayed in the application.

## 9. Application Features

### Chatbot

- Ask questions about the college FAQ dataset.
- View answers generated using retrieved context.
- View retrieved source documents.
- View hybrid similarity scores.
- Maintain chat history.

### Custom Dataset Upload

- Upload CSV files containing `question` and `answer` columns.
- Clean missing and duplicate records.
- Generate embeddings for uploaded documents.
- Store each uploaded dataset separately.
- Ask questions using the uploaded dataset.

### Multiple LLM Selection

The application provides two model options:

- GPT-OSS 20B
- GPT-OSS 120B

Users can select a model from the application sidebar.

### Evaluation Page

The evaluation page runs predefined test questions against the selected dataset and LLM.

It includes:
- Supported questions.
- Unsupported questions.
- Expected answers or fallback responses.
- Actual chatbot responses.
- Retrieved source information.
- Test status and pass rate.

The evaluation checks expected source availability and fallback behaviour. It does not independently verify the factual correctness of every generated answer.

## 10. Testing and Evaluation

The chatbot was tested using both the original college FAQ dataset and a custom uploaded dataset.

### Observed Test Results

| Dataset | LLM | Passed | Failed | Pass Rate |
|---|---|---:|---:|---:|
| Original College FAQ | GPT-OSS 20B | 10 | 0 | 100% |
| Uploaded Dataset | GPT-OSS 20B | 8 | 0 | 100% |
| Uploaded Dataset | GPT-OSS 120B | 8 | 0 | 100% |

The tests included factual questions, paraphrased questions and unsupported questions.

These results represent the observed programmed evaluation checks, not a guarantee of complete factual accuracy.

Refer to `reports/test_report.md` for the detailed test report.

## 11. Expected Behaviour

The chatbot should:

- Answer questions using the selected dataset.
- Retrieve relevant documents.
- Display source documents and similarity scores.
- Support custom CSV dataset uploads.
- Allow users to select an LLM.
- Avoid using outside knowledge.
- Return the exact fallback message when information is unavailable.
- Evaluate supported and unsupported questions.

## 12. Future Improvements

- Improve retrieval accuracy.
- Add more evaluation metrics.
- Improve answer validation.
- Support additional dataset formats.
- Add more LLM options.
- Improve handling of complex multi-part questions.
