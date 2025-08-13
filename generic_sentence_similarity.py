import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

def evaluate_model(csv_path, model_name, threshold=0.8):
    # Load CSV
    df = pd.read_csv(csv_path)
    questions = df['question'].astype(str).tolist()
    tags = df['tag'].astype(str).tolist()

    # Load model
    model = SentenceTransformer(model_name)
    embeddings = model.encode(questions, convert_to_numpy=True, show_progress_bar=True)

    # Track results
    total_pairs = 0
    correct_pairs = 0

    # Compare each question with every other question
    for i in range(len(questions)):
        for j in range(i+1, len(questions)):
            score = cosine_similarity([embeddings[i]], [embeddings[j]])[0][0]
            same_tag = tags[i] == tags[j]
            total_pairs += 1
            if score >= threshold and same_tag:
                correct_pairs += 1

    print(f"Model: {model_name}")
    print(f"Threshold: {threshold*100:.0f}%")
    print(f"Total pairs checked: {total_pairs}")
    print(f"Correctly detected semantic similarity: {correct_pairs}")
    print(f"Accuracy: {correct_pairs/total_pairs*100:.2f}%")

if __name__ == "__main__":
    # Example usage
    evaluate_model(
        csv_path="landBotTest.csv", 
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", 
        threshold=0.8
    )