import os
import time
from settings import settings
from mistralai.client import Mistral
from tracking import log_tokens
from pydantic import BaseModel, Field

class HotpotAnswer(BaseModel):
    answer: str = Field(description="The exact shot answer ONLY. DO NOT write a full sentence or repeat the question.")

class DecomposedQuestions(BaseModel):
    questions: list[str] = Field(description="Ordered list of single hop questions")

class LLM:
    def __init__(self, model="ministral-3b-latest"):
        self.model = model
        
    def response(self, message: str, response_format=HotpotAnswer):
        for i in range(3):
            try:
                print(f"Attempt {i+1}/3")
                with Mistral(api_key=settings.MISTRAL_API_KEY) as mistral:
                    response = mistral.chat.parse(
                        model=self.model,
                        messages=[
                            {
                                "role": "user",
                                "content": message
                            }
                        ],
                        response_format=response_format,
                        temperature=0
                    )
                log_tokens(model=self.model, response=response)
                return response.choices[0].message.parsed
            except Exception as e:
                time.sleep(3)

    def run(self, dataset, sample_size=1, strategy="Zero"):
        runs = []
        dataset.load_hotpot()
        sample = dataset.df_test.iloc[:sample_size]
           
        for index, (id, question, ground_truth) in enumerate(zip(sample["id"], sample["question"], sample["answer"])):
            print(f"\n[{index+1}/{len(sample)}] Running [{strategy} Shot Prompting] on Question: {question}")

            if strategy == "Zero":
                prompt = f"""Answer the following question.
                
                Instructions:
                - Determine key information necessary to answer the question
                - Use your knowledge to connect relevant facts if necessary
                - Return the shortest correct answer
                - Do not explain the reasoning or repeat the question

                Question:
                {question}
                
                Answer:"""
            elif strategy == "Few":
                prompt = f"""Answer the following question.

                Examples:

                Question: The Oberoi family is part of a hotel company that has a head office in what city?
                Answer: Delhi

                Question: Which band was formed earlier, LostAlone or Guster?
                Answer: Guster

                ---

                Question:
                {question}"""
            else:
                raise ValueError(f"Unknown Strategy: {strategy}")
            
            response = self.response(prompt, HotpotAnswer).answer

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