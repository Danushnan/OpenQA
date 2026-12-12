from dataset import Dataset
from vectordb import VectorDB
from llm import LLM
from rag import StandardRAG, DecomposedRAG  # Import your strategies
from tracking import save_run

SAMPLE_SIZE = 2
TOP_K = 3

def main():
    print("Initialising VectorDB")
    db = VectorDB()
    print("Initialising Mistral")
    mistral = LLM("mistral-small-latest")
    print("Loading Dataset")
    dataset = Dataset()

    #mistral.use_query_rewriter = True
    rag_strategy = DecomposedRAG(dataset=dataset, vectordb=db, llm=mistral, top_k=TOP_K)
    rag_strategy.initialize_pipeline()
    experiment = rag_strategy.run(sample_size=SAMPLE_SIZE)
    #experiment = mistral.run(sample_size=SAMPLE_SIZE, dataset=dataset, strategy="Few")
    
    runs = experiment["runs"]
    retrieval_searches = 0
    for run in runs:
        if "decomposed_questions" in run:
            retrieval_searches += len(run["decomposed_questions"])
        elif "retrieved_documents" in run:
            retrieval_searches += 1

    experiment["statistics"] = {
        "llm_calls": mistral.llm_calls,
        "retrieval_searches": retrieval_searches,
        "average_tokens_per_question": mistral.total_tokens / len(runs)
    }
    save_run(experiment)

if __name__ == "__main__":
    print("Starting Program")
    main()