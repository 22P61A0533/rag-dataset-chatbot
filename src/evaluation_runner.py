
from evaluation import get_evaluation_questions
from chatbot import ask_chatbot_with_sources, FALLBACK
from uploaded_dataset_chatbot import ask_uploaded_chatbot_with_sources


def run_evaluation(model_name, dataset_mode="Original College FAQ", dataset_id=None):
    test_questions = get_evaluation_questions(dataset_mode, dataset_id)

    results = []

    for test_case in test_questions:
        question = test_case["question"]
        expected_behavior = test_case["expected_behavior"]

        try:
            if dataset_mode == "Original College FAQ":
                chatbot_result = ask_chatbot_with_sources(
                    question,
                    model_name=model_name
                )
            else:
                chatbot_result = ask_uploaded_chatbot_with_sources(
                    question,
                    dataset_id,
                    model_name=model_name
                )

            actual_answer = chatbot_result["answer"]
            sources = chatbot_result["sources"]

            if expected_behavior == "fallback":
                passed = actual_answer.strip() == FALLBACK
                check = "Correct fallback" if passed else "Expected fallback"

            else:
                expected_question = test_case["expected_question"]

                correct_source_found = any(
                    f"Question: {expected_question}" in source["document"]
                    for source in sources
                )

                answer_generated = actual_answer.strip() != FALLBACK

                passed = correct_source_found and answer_generated

                if correct_source_found and answer_generated:
                    check = "Expected source retrieved and answer generated"
                elif not correct_source_found:
                    check = "Expected source not retrieved"
                else:
                    check = "Fallback returned unexpectedly"

            results.append({
                "question": question,
                "expected": test_case["expected"],
                "actual": actual_answer,
                "sources": sources,
                "check": check,
                "status": "PASS" if passed else "FAIL"
            })

        except Exception as error:
            results.append({
                "question": question,
                "expected": test_case["expected"],
                "actual": f"Error: {error}",
                "sources": [],
                "check": "Evaluation error",
                "status": "ERROR"
            })

    total = len(results)
    passed_count = sum(
        1 for result in results if result["status"] == "PASS"
    )
    failed_count = total - passed_count
    pass_rate = (passed_count / total) * 100 if total else 0

    return {
        "results": results,
        "total": total,
        "passed": passed_count,
        "failed": failed_count,
        "pass_rate": pass_rate
    }
