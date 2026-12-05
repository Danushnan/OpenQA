from abc import ABC, abstractmethod
from decomposition import decompose_question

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

        print(f"Current DB count: {self.vectordb.collection.count()}")
        if self.vectordb.collection.count() < len(chunks):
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
        sample = self.dataset.df_test.iloc[:sample_size]
        
        for index, (id, question, ground_truth) in enumerate(zip(sample["id"], sample["question"], sample["answer"])):
            print(f"\n[{index+1}/{len(sample)}] Running [{self.name}] on Question: {question}")
            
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
                "strategy_name": self.name,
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
        answers = self.vectordb.query_db(query=question, n_results=self.top_k)
        context = "\n\n".join(
            f"Document {index + 1}:\n{answer['documents']}"
            for index, answer in enumerate(answers)
        )
        
        prompt = self.create_prompt(question, context)

        response = self.llm.response(prompt).answer
        return response, answers, prompt, {}


class DecomposedRAG(BaseRAG):
    """Rag using question decomposition"""
    name = "DecomposedRAG"

    def run_query(self, question, id):
        question_list = decompose_question(llm_client=self.llm, question=question, question_id=id)
        
        answers = []
        for q in question_list:
            answers.extend(self.vectordb.query_db(query=q, n_results=self.top_k))
            
        context = "\n\n".join(
            f"Document {index + 1}:\n{answer['documents']}"
            for index, answer in enumerate(answers)
        )
        
        prompt = self.create_prompt(question, context)
        
        response = self.llm.response(prompt).answer
        print(f"Decomposed Questions: {question_list}")
        print(f"Selected Evidence: {context}")
        
        return response, answers, prompt, {"decomposed_questions": question_list}