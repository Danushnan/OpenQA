from dataset import Dataset
from vectordb import VectorDB


def main():
    ds = Dataset()
    ds.load_hotpot()
    chunks = ds.create_chunks()
    db = VectorDB(model_name="BAAI/bge-large-en-v1.5", db_path="faiss_db")
    db.add_chunks(chunks, gpu_batch_size=128, db_batch_size=5000)


if __name__ == "__main__":
    main()