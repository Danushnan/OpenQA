import os
import time
from settings import settings
from mistralai.client import Mistral
from tracking import log_tokens
from pydantic import BaseModel, Field
import json
import time
import re
import random
from tqdm import tqdm
import numpy as np
import io

class HotpotAnswer(BaseModel):
    answer: str = Field(description="The exact shot answer ONLY. DO NOT write a full sentence or repeat the question.")

class DecomposedQuestions(BaseModel):
    questions: list[str] = Field(description="Ordered list of single hop questions")

class LLM:
    def __init__(self, model="ministral-3b-latest"):
        self.model = model
        self.use_query_rewriter = False
        self.llm_calls = 0
        self.total_tokens = 0
        
    def response(self, message: str, response_format=HotpotAnswer):
        for i in range(3):
            try:
                self.llm_calls += 1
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
                self.total_tokens += response.usage.total_tokens
                log_tokens(model=self.model, response=response)
                return response.choices[0].message.parsed
            except Exception as e:
                time.sleep(3)

    def run(self, dataset, sample_size=1, strategy="Zero"):
        runs = []
        dataset.load_hotpot()
        sample = dataset.df_test.sample(n=sample_size, random_state=83)
           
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
            
            parsed = self.response(prompt, HotpotAnswer)
            if parsed is not None:
                response = parsed.answer
            else:
                response = ""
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

def _backoff_seconds(exc, attempt, base = 2.0, cap = 60.0):
    retry_after = None
    http_res = getattr(exc, "http_res", None) or getattr(exc, "raw_response", None)
    if http_res is not None and getattr(http_res, "headers", None):
        ra = http_res.headers.get("retry-after") or http_res.headers.get("Retry-After")
        if ra:
            try:
                retry_after = float(ra)
            except ValueError:
                retry_after = None

    if retry_after is not None and retry_after > 0:
        return min(retry_after + random.uniform(0.1, 0.5), cap)

    delay = min(base * (2 ** attempt), cap)
    return delay + random.uniform(0.1, 1.0)


class BatchedLLM(LLM):
    _RETRYABLE_STATUS = {429, 500, 502, 503, 504}

    def __init__(self, model: str = "ministral-3b-latest"):
        super().__init__(model=model)
        self._client = Mistral(api_key=settings.MISTRAL_API_KEY)

    def _call_with_retry(self, fn, *args, max_retries: int = 6, base_delay: float = 5.0, **kwargs):
        """Retries transient Mistral API (429/5xx) and network errors with exponential backoff."""
        for attempt in range(max_retries):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                status = getattr(e, "status_code", None)
                is_transient = status in self._RETRYABLE_STATUS or isinstance(e, (ConnectionError, TimeoutError))
                if not is_transient or attempt == max_retries - 1:
                    raise
                time.sleep(min(base_delay * (2 ** attempt), 60.0))

    def _build_response_format_payload(self, response_format) -> dict:
        """Converts a Pydantic model into a compact strict JSON schema response_format."""
        raw = response_format.model_json_schema()
        props = {
            k: {pk: pv for pk, pv in v.items() if pk not in ("title", "description")}
            for k, v in raw.get("properties", {}).items()
        }
        return {
            "type": "json_schema",
            "json_schema": {
                "name": response_format.__name__,
                "schema": {
                    "type": "object",
                    "properties": props,
                    "required": raw.get("required", []),
                    "additionalProperties": False,
                },
                "strict": True,
            },
        }

    def _parse_content(self, raw: str, response_format):
        """Parses structured JSON with your existing regex/line fallback."""
        try:
            return response_format.model_validate_json(raw)
        except Exception:
            raw = (raw or "").strip()
            if response_format is HotpotAnswer:
                m = re.search(r'"answer"\s*:\s*"([^"]*)', raw)
                ans = m.group(1) if m else (raw.splitlines()[0].strip(' "{}') if raw else "")
                return HotpotAnswer(answer=ans)

            lines = [ln.strip(' -•1234567890."[]{},') for ln in raw.splitlines() if ln.strip()]
            return DecomposedQuestions(questions=lines[:2] or [raw])

    def run_batch_api(
        self,
        prompts_by_idx: dict,
        response_format=HotpotAnswer,
        max_tokens: int = 256,
        poll_interval: float = 5.0,
        desc: str = "Mistral Batch",
        on_error: str = "raise",
        cleanup_files: bool = True,
    ):
        if not prompts_by_idx:
            return {}, 0.0, 0.0

        rf_payload = self._build_response_format_payload(response_format)

        # Build batch request entries keyed by str(idx)
        requests_payload = [
            {
                "custom_id": str(idx),
                "body": {
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "max_tokens": max_tokens,
                    "response_format": rf_payload,
                },
            }
            for idx, prompt in prompts_by_idx.items()
        ]

        t0 = time.perf_counter()

        # 1. Always upload compact JSONL file and create job via input_files
        jsonl_bytes = "\n".join(
            json.dumps(r, separators=(",", ":"), ensure_ascii=False)
            for r in requests_payload
        ).encode("utf-8")

        uploaded = self._call_with_retry(
            self._client.files.upload,
            file={"file_name": "batch_requests.jsonl", "content": io.BytesIO(jsonl_bytes)},
            purpose="batch",
        )
        job = self._call_with_retry(
            self._client.batch.jobs.create,
            input_files=[uploaded.id],
            model=self.model,
            endpoint="/v1/chat/completions",
        )

        # 2. Poll until terminal status with tqdm progress bar
        with tqdm(total=len(requests_payload), desc=desc) as pbar:
            completed_prev = 0
            while job.status in ("QUEUED", "RUNNING"):
                time.sleep(poll_interval)
                job = self._call_with_retry(self._client.batch.jobs.get, job_id=job.id)
                done_now = (job.succeeded_requests or 0) + (job.failed_requests or 0)
                if done_now > completed_prev:
                    pbar.update(done_now - completed_prev)
                    completed_prev = done_now

        total_elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if job.status != "SUCCESS":
            if on_error == "raise":
                raise RuntimeError(f"Mistral batch job {job.id} ended with status: {job.status}")
            return {}, 0.0, 0.0

        # 3. Download and parse output file
        output_stream = self._call_with_retry(self._client.files.download, file_id=job.output_file)
        output_text = output_stream.read().decode("utf-8")

        # Restore original key types (int vs str)
        orig_keys = {str(k): k for k in prompts_by_idx.keys()}
        parsed_map = {}
        toks = []

        for line in output_text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            cid = row["custom_id"]
            orig_idx = orig_keys[cid]

            if row.get("error") or row.get("response", {}).get("status_code") != 200:
                if on_error == "raise":
                    raise RuntimeError(f"Batch item {cid} failed: {row.get('error')}")
                continue

            body = row["response"]["body"]
            raw_content = body["choices"][0]["message"]["content"]
            parsed_map[orig_idx] = self._parse_content(raw_content, response_format)

            usage = body.get("usage") or {}
            toks.append(usage.get("total_tokens", 0))

        # 4. Clean up remote batch files
        if cleanup_files:
            for fid in [uploaded.id, *(job.input_files or []), job.output_file, job.error_file]:
                if fid:
                    try:
                        self._client.files.delete(file_id=fid)
                    except Exception:
                        pass

        mean_lat = total_elapsed_ms / len(parsed_map) if parsed_map else 0.0
        mean_tok = float(np.mean(toks)) if toks else 0.0
        return parsed_map, mean_lat, mean_tok