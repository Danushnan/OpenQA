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

    mistral.use_query_rewriter = True
    rag_strategy = StandardRAG(dataset=dataset, vectordb=db, llm=mistral, top_k=TOP_K)
    rag_strategy.initialize_pipeline()
    experiment = rag_strategy.run(sample_size=SAMPLE_SIZE)
    # experiment = mistral.run(sample_size=SAMPLE_SIZE, dataset=dataset, strategy="Few")
    
    save_run(experiment, llm_calls=mistral.llm_calls, total_tokens=mistral.total_tokens)

if __name__ == "__main__":
    print("Starting Program")
    main()