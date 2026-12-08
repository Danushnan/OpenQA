import os
import time
from settings import settings
from mistralai.client import Mistral
from tracking import log_tokens
from pydantic import BaseModel, Field
import json
import time
import re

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

class BatchedLLM(LLM):
    def __init__(self, model: str = "ministral-3b-latest"):
        super().__init__(model=model)
        self._client = Mistral(api_key=settings.MISTRAL_API_KEY)

    def response_with_metrics(
        self,
        message: str,
        response_format=HotpotAnswer,
        max_tokens: int = 128,
        max_retries: int = 5,
    ):
        for attempt in range(max_retries):
            try:
                t0 = time.perf_counter()
                resp = self._client.chat.parse(
                    model=self.model,
                    messages=[{"role": "user", "content": message}],
                    response_format=response_format,
                    temperature=0,
                    max_tokens=max_tokens,
                )
                lat_ms = (time.perf_counter() - t0) * 1000.0
                log_tokens(model=self.model, response=resp)
                toks = getattr(resp.usage, "total_tokens", 0) or 0
                return resp.choices[0].message.parsed, lat_ms, toks
            except json.JSONDecodeError:
                t0 = time.perf_counter()
                resp = self._client.chat.complete(
                    model=self.model,
                    messages=[{"role": "user", "content": message}],
                    temperature=0,
                    max_tokens=max_tokens,
                )
                lat_ms = (time.perf_counter() - t0) * 1000.0
                log_tokens(model=self.model, response=resp)
                toks = getattr(resp.usage, "total_tokens", 0) or 0
                raw = (resp.choices[0].message.content or "").strip()

                if response_format is HotpotAnswer:
                    m = re.search(r'"answer"\s*:\s*"([^"]*)', raw)
                    ans = m.group(1) if m else raw.splitlines()[0].strip(' "{}')
                    return HotpotAnswer(answer=ans), lat_ms, toks

                lines = [ln.strip(' -•1234567890."[]{},') for ln in raw.splitlines() if ln.strip()]
                return DecomposedQuestions(questions=lines[:2] or [raw]), lat_ms, toks
            except Exception:
                if attempt == max_retries - 1:
                    raise
                time.sleep(1.5 * (2 ** attempt))