import json

def decompose_question(llm_client, question: str, question_id: str) -> list[str]:
    prompt = f"""
        You are an expert at query decomposition for retrieval-augmented generation.
        Break down the following complex multi-hop question into a sequence of simpler, 1-hop sub-questions.
        
        Instructions:
        - Return ONLY a valid JSON array of strings (e.g., ["question 1", "question 2"]).
        - Do not include markdown code blocks (like ```json), commentary, or extra text. Just raw JSON.
        
        Complex Question: {question}
        """

    raw_response = llm_client.response(prompt, question_id).strip()

    if raw_response.startswith("```"):
        raw_response = raw_response.strip("`").replace("json\n", "").strip()

    try:
        return json.loads(raw_response)
    except json.JSONDecodeError:
        return [line.strip("- *1234567890. ") for line in raw_response.split("\n") if line.strip()]