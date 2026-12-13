from abc import ABC, abstractmethod
from decomposition import decompose_question
from query_writer import rewrite_query

class BaseRAG(ABC):
    """Base clase that all other RAG classes use"""
    def __init__(self, dataset, vectordb, llm, top_k=3):
        self.dataset = dataset
        self.vectordb = vectordb
        self.llm = llm
        self.top_k = top_k

    def initialize_pipeline(self):
        print("Loading Dataset")
        self.dataset.load_hotpot()

        print("Creating Chunks")
        chunks = self.dataset.create_chunks()

        print(f"Current DB count: {self.vectordb.count()}")
        if self.vectordb.count() < len(chunks):
            self.vectordb.add_chunks(chunks)
        else:
            print("All chunks already indexed!")

    @abstractmethod
    def run_query(self, question, id):
        pass

    def create_prompt(self, question, context):
        return f"""You are a question answering assistant. Answer the question using the provided context.

Instructions:
- Use the context as your main source of information
- Combine information from multiple documents if necessary
- If the context does not have enough evidence, provide your best answer based on the current evidence
- Return only the shortest exact answer. Do not explain your reasoning or repeat the question

Examples:

Question: The Oberoi family is part of a hotel company that has a head office in what city?
Answer: Delhi

Question: Which band was formed earlier, LostAlone or Guster?
Answer: Guster
---

Context:
{context}

Question:
{question}

Answer:"""

    def run(self, sample_size=1):
        runs = []
        sample = self.dataset.df_test.sample(n=sample_size, random_state=83)
        
        for index, (id, question, ground_truth) in enumerate(zip(sample["id"], sample["question"], sample["answer"])):
            if self.llm.use_query_rewriter is True:
                strategy_name = f"Query Rewriter + {self.name}"
            else:
                strategy_name = self.name
            print(f"\n[{index+1}/{len(sample)}] Running [{strategy_name}] on Question: {question}")
            
            response, answers, prompt, extra_metadata = self.run_query(question, id)
            
            print(f"Answer: {response}\n")

            run = {
                "id": id,
                "question": question,
                "ground_truth": ground_truth,
                "response": response,
                "retrieved_documents": answers,
                "prompt": prompt,
                **extra_metadata
            }
            runs.append(run)

        experiment = {
            "configuration": {
                "strategy_name": strategy_name,
                "top_k": self.top_k,
                "retrieval_model": self.vectordb.model_name,
                "llm_model": self.llm.model
            },
            "runs": runs
        }
        return experiment


class StandardRAG(BaseRAG):
    """Standard RAG strategy."""
    name = "StandardRAG"

    def run_query(self, question, id):
        search_query = question
        metadata = {}
        if self.llm.use_query_rewriter is True:
            search_query = rewrite_query(self.llm, question)
            metadata["rewritten_question"] = search_query

        answers = self.vectordb.query_db(query=search_query, n_results=self.top_k)
        context = "\n\n".join(
            f"Document {index + 1}:\n{answer['documents']}"
            for index, answer in enumerate(answers)
        )
        
        prompt = self.create_prompt(question, context)

        parsed = self.llm.response(prompt)
        if parsed is not None:
            response = parsed.answer
        else:
            response = ""
        return response, answers, prompt, metadata


class DecomposedRAG(BaseRAG):
    """Rag using question decomposition"""
    name = "DecomposedRAG"

    def run_query(self, question, id):
        search_query = question
        metadata = {}
        if self.llm.use_query_rewriter is True:
            search_query = rewrite_query(self.llm, question)
            metadata["rewritten_question"] = search_query

        question_list = decompose_question(llm_client=self.llm, question=search_query, question_id=id)

        metadata["decomposed_questions"] = question_list

        answers = []
        for q in question_list:
            answers.extend(self.vectordb.query_db(query=q, n_results=self.top_k))
            
        context = "\n\n".join(
            f"Document {index + 1}:\n{answer['documents']}"
            for index, answer in enumerate(answers)
        )
        
        prompt = self.create_prompt(question, context)
        
        parsed = self.llm.response(prompt)
        if parsed is not None:
            response = parsed.answer
        else:
            response = ""
        return response, answers, prompt, metadata
        print(f"Decomposed Questions: {question_list}")
        print(f"Selected Evidence: {context}")
        
        return response, answers, prompt, metadata