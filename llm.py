import os
from settings import settings
from mistralai.client import Mistral
from tracking import log_tokens

class LLM:
    def __init__(self, model="ministral-3b-latest"):
        self.model = model
        
    def response(self, message: str):
        with Mistral(api_key=settings.MISTRAL_API_KEY) as mistral:
            response = mistral.chat.complete(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": message
                    }
                ]
            )
        log_tokens(model=self.model, response=response)
        return response.choices[0].message.content

    def run(self, dataset, sample_size=1, strategy="Zero"):
        runs = []
        dataset.load_hotpot()
        sample = dataset.df_test.iloc[:sample_size]
           
        for index, (id, question, ground_truth) in enumerate(zip(sample["id"], sample["question"], sample["answer"])):
            print(f"\n[{index+1}/{len(sample)}] Running [{strategy} Shot Prompting] on Question: {question}")

            if strategy == "Zero":
                prompt = f"""
                You are a question-answering assistant.
        
                Answer the question.
        
                Instructions:
                - Keep your answer concise.
                - Return only the answer, without explanations.
        
                Question:
                {question}
        
                Answer:
                """
            elif strategy == "Few":
                prompt = f"""
                You are a question-answering assistant.

                Answer the question.

                Here are some examples:

                Question: What is the capital of France?
                Answer: Paris

                Question: Who wrote the novel Pride and Prejudice?
                Answer: Jane Austen

                Question: What is the largest planet in our solar system?
                Answer: Jupiter

                Instructions:
                - Keep your answer concise.
                - Return only the answer, without explanations.

                Question:
                {question}

                Answer:
                """
            else:
                raise ValueError(f"Unknown Strategy: {strategy}")
            
            response = self.response(prompt)
            
            print(f"Answer: {response}\n")

            run = {
                "id": id,
                "question": question,
                "ground_truth": ground_truth,
                "response": response,
                "prompt": prompt,
            }
            runs.append(run)

        experiment = {
            "configuration": {
                "strategy_name": f"{strategy} Shot Prompting",
                "llm_model": self.model
            },
            "runs": runs
        }
        return experiment