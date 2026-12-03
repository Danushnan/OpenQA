from dataset import Dataset
from vectordb import VectorDB
from llm import LLM
from rag import StandardRAG, DecomposedRAG  # Import your strategies
from tracking import save_run

NUM_RUNS = 100
TOP_K = 3

def main():

    print("Initialising VectorDB")
    db = VectorDB()
    print("Initialising Mistral")
    mistral = LLM()
    print("Loading Dataset")
    dataset = Dataset()
    
    rag_strategy = DecomposedRAG(dataset=dataset, vectordb=db, llm=mistral, top_k=3)
    rag_strategy.initialize_pipeline()
    experiment = rag_strategy.run(sample_size=1)
    save_run(experiment)

if __name__ == "__main__":
    print("Starting Program")
    main()