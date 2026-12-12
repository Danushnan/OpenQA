from pydantic import BaseModel

class RewrittenQuestion(BaseModel):
    rewritten_question: str

def rewrite_query(llm, question):
    prompt = f"""
            Rewrite the document for document retrieval. Keep all of the names,
            dates and relationships. Do not answer the question. DO NOT mention 
            keeping all the names, dates and relationships. Also do not mention that the query was rewritten
            Question: {question}"""

    result = llm.response(prompt, response_format=RewrittenQuestion)
    if result is None:
        return question
    return result.rewritten_question