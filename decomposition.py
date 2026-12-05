import json
from llm import DecomposedQuestions

def decompose_question(llm_client, question: str, question_id: str) -> list[str]:
    prompt = f"""
        You are an expert at query decomposition for retrieval-augmented generation.
        Break down the following complex multi-hop question into a sequence of simpler, 1-hop sub-questions.
        
        Instructions:
        - Return ONLY a valid JSON array of strings (e.g., ["question 1", "question 2"]).
        - Do not include markdown code blocks (like ```json), commentary, or extra text. Just raw JSON.
        
        Complex Question: {question}
        """

    raw_response = llm_client.response(prompt, DecomposedQuestions)

    return raw_response.questions