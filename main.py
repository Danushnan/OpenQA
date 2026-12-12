import argparse
from dataset import Dataset
from vectordb import VectorDB
from llm import LLM
from rag import StandardRAG, DecomposedRAG
from tracking import save_run

SAMPLE_SIZE = 500
TOP_K = 3

def main():
    parser =argparse.ArgumentParser()

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--zeroshot", action="store_true")
    group.add_argument("--fewshot", action="store_true")
    group.add_argument("--standardrag", action="store_true")
    group.add_argument("--decomposerag", action="store_true")

    parser.add_argument("--model", default="mistral-small-latest")
    parser.add_argument("--samplesize", type=int, default=SAMPLE_SIZE)
    parser.add_argument("--topk", type=int, default=TOP_K)
    parser.add_argument("--queryrewriting", action="store_true")
    args = parser.parse_args()

    shot_strategy = None
    if args.zeroshot:
        shot_strategy = "Zero"
    elif args.fewshot:
        shot_strategy = "Few"

    if args.samplesize < 1 and args.topk < 1:
        parser.error("--samplesize and --topk have to be positive")

    if args.queryrewriting and shot_strategy:
        parser.error("--queryrewriting is unavailable for shot strategies")

    print("Loading Dataset")
    dataset = Dataset()
    print("Initialising Mistral")
    mistral = LLM(args.model)
    mistral.use_query_rewriter = args.queryrewriting

    if shot_strategy:
        experiment = mistral.run(sample_size=args.samplesize, dataset=dataset, strategy=shot_strategy)
    else:
        print("Initialising VectorDB")
        db = VectorDB()
        if args.decomposerag:
            rag_strategy = DecomposedRAG(dataset=dataset, vectordb=db, llm=mistral, top_k=args.topk)
        elif args.standardrag:
            rag_strategy = StandardRAG(dataset=dataset, vectordb=db, llm=mistral, top_k=args.topk)
        rag_strategy.initialize_pipeline()
        experiment = rag_strategy.run(sample_size=args.samplesize)

    save_run(experiment, llm_calls=mistral.llm_calls, total_tokens=mistral.total_tokens)

if __name__ == "__main__":
    print("Starting Program")
    main()