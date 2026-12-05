from dataset import Dataset
from vectordb import VectorDB
from llm import LLM
from rag import StandardRAG, DecomposedRAG  # Import your strategies
from tracking import save_run

SAMPLE_SIZE = 100
TOP_K = 5

def main():

    print("Initialising VectorDB")
    db = VectorDB()
    print("Initialising Mistral")
    mistral = LLM()
    print("Loading Dataset")
    dataset = Dataset()
    
    # rag_strategy = StandardRAG(dataset=dataset, vectordb=db, llm=mistral, top_k=TOP_K)
    # rag_strategy.initialize_pipeline()
    # experiment = rag_strategy.run(sample_size=SAMPLE_SIZE)
    experiment = mistral.run(sample_size=SAMPLE_SIZE, dataset=dataset, strategy="Zero")
    save_run(experiment)

if __name__ == "__main__":
    print("Starting Program")
    main()