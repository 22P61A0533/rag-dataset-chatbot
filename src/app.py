
import streamlit as st

from chatbot import ask_chatbot_with_sources, AVAILABLE_MODELS
from dataset_manager import process_uploaded_dataset
from uploaded_dataset_store import store_uploaded_dataset
from uploaded_dataset_chatbot import ask_uploaded_chatbot_with_sources
from evaluation_runner import run_evaluation


# Page configuration
st.set_page_config(
    page_title="College FAQ RAG Chatbot",
    page_icon="📚",
    layout="centered"
)


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_dataset_id" not in st.session_state:
    st.session_state.uploaded_dataset_id = None

if "evaluation_results" not in st.session_state:
    st.session_state.evaluation_results = None


# Sidebar navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a page:",
    ["Chatbot", "Evaluation"]
)


# Dataset settings
st.sidebar.header("Dataset Settings")

dataset_mode = st.sidebar.radio(
    "Choose your dataset:",
    ["Original College FAQ", "Upload Your Own Dataset"]
)


# LLM settings
st.sidebar.header("LLM Settings")

selected_model_label = st.sidebar.selectbox(
    "Choose your LLM model:",
    options=list(AVAILABLE_MODELS.keys()),
    index=0
)

selected_model = AVAILABLE_MODELS[selected_model_label]


# Upload dataset
if dataset_mode == "Upload Your Own Dataset":

    st.sidebar.write(
        "Upload a CSV file with question and answer columns."
    )

    uploaded_file = st.sidebar.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            dataset_info = process_uploaded_dataset(uploaded_file)

            dataset_id = dataset_info["dataset_id"]

            if st.session_state.uploaded_dataset_id != dataset_id:

                with st.spinner(
                    "Processing dataset and generating embeddings..."
                ):

                    store_uploaded_dataset(
                        dataset_id,
                        dataset_info["documents"]
                    )

                st.session_state.uploaded_dataset_id = dataset_id
                st.session_state.messages = []
                st.session_state.evaluation_results = None

            st.sidebar.success("Dataset uploaded successfully!")

            st.sidebar.write(
                "Valid records:",
                dataset_info["total_records"]
            )

        except Exception as error:

            st.sidebar.error(
                f"Dataset upload failed: {error}"
            )


# CHATBOT PAGE
if page == "Chatbot":

    st.title("College FAQ Chatbot")

    st.write(
        "Ask questions using the original College FAQ dataset "
        "or upload your own CSV dataset."
    )

    # Display chat history
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant" and message.get("sources"):

                with st.expander("View retrieved sources"):

                    for source in message["sources"]:

                        if message.get("dataset_mode") == "Upload Your Own Dataset":
                            st.write(
                                f"Uploaded Dataset Record: {source['record_number']}"
                            )
                        else:
                            st.write(
                                f"FAQ Record: {source['record_number']}"
                            )

                        st.write(
                            "Hybrid relevance score:",
                            round(source["score"], 4)
                        )

                        st.text(source["document"])
                        st.divider()

    # Chat input
    if (
        dataset_mode == "Original College FAQ"
        or st.session_state.uploaded_dataset_id is not None
    ):

        user_question = st.chat_input("Ask your question here...")

    else:

        user_question = None

        st.info(
            "Upload a valid CSV dataset before asking questions."
        )

    # Process question
    if user_question:

        st.session_state.messages.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):

            with st.spinner("Searching the selected dataset..."):

                try:

                    if dataset_mode == "Original College FAQ":

                        result = ask_chatbot_with_sources(
                            user_question,
                            model_name=selected_model
                        )

                    else:

                        result = ask_uploaded_chatbot_with_sources(
                            user_question,
                            st.session_state.uploaded_dataset_id,
                            model_name=selected_model
                        )

                    answer = result["answer"]
                    sources = result["sources"]

                    st.markdown(answer)

                    if sources:

                        with st.expander("View retrieved sources"):

                            for source in sources:

                                if dataset_mode == "Upload Your Own Dataset":
                                    st.write(
                                        f"Uploaded Dataset Record: {source['record_number']}"
                                    )
                                else:
                                    st.write(
                                        f"FAQ Record: {source['record_number']}"
                                    )

                                st.write(
                                    "Hybrid relevance score:",
                                    round(source["score"], 4)
                                )

                                st.text(source["document"])
                                st.divider()

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "dataset_mode": dataset_mode,
                        "model": selected_model_label
                    })

                except Exception as error:

                    st.error(f"Something went wrong: {error}")


# EVALUATION PAGE
elif page == "Evaluation":

    st.title("Chatbot Evaluation")

    st.write(
        "Evaluate chatbot responses using predefined test questions."
    )

    st.info(
        "The evaluation contains 10 test questions, including "
        "supported and unsupported questions."
    )

    if (
        dataset_mode == "Upload Your Own Dataset"
        and st.session_state.uploaded_dataset_id is None
    ):

        st.warning("Please upload a valid CSV dataset first.")

    else:

        st.write("Selected dataset:", dataset_mode)
        st.write("Selected LLM:", selected_model_label)

        if st.button("Run Evaluation", type="primary"):

            with st.spinner(
                "Running evaluation tests. This may take some time..."
            ):

                try:

                    st.session_state.evaluation_results = run_evaluation(
                        model_name=selected_model,
                        dataset_mode=dataset_mode,
                        dataset_id=st.session_state.uploaded_dataset_id
                    )

                except Exception as error:

                    st.error(f"Evaluation failed: {error}")

        evaluation = st.session_state.evaluation_results

        if evaluation:

            st.subheader("Evaluation Summary")

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Tests", evaluation["total"])
            col2.metric("Passed", evaluation["passed"])
            col3.metric("Failed", evaluation["failed"])

            st.metric(
                "Pass Rate",
                f"{evaluation['pass_rate']:.1f}%"
            )

            st.progress(
                evaluation["pass_rate"] / 100
            )

            st.subheader("Detailed Test Results")

            for index, result in enumerate(
                evaluation["results"], start=1
            ):

                status = result["status"]

                with st.expander(
                    f"Test {index}: {status} - {result['question']}"
                ):

                    st.write("**Expected behaviour:**")
                    st.write(result["expected"])

                    st.write("**Actual chatbot response:**")
                    st.write(result["actual"])

                    st.write("**Retrieved sources:**")

                    if result["sources"]:

                        for source in result["sources"]:

                            st.write(
                                f"Record: {source['record_number']}"
                            )

                            st.write(
                                "Hybrid relevance score:",
                                round(source["score"], 4)
                            )

                            st.text(source["document"])

                    else:

                        st.write("No sources retrieved.")

            st.caption(
                "Note: PASS checks expected answer/fallback behaviour "
                "and source availability. It does not independently "
                "verify factual correctness of every generated answer."
            )
