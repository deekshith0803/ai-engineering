import dotenv
from sentence_transformers import SentenceTransformer, util

dotenv.load_dotenv()

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

def find_closest(qurry, sentence):
    embeddings = model.encode(sentence)
    qurry_embedding = model.encode(qurry)

    colsest_index = 0
    closest_score = -1

    for index, vector in enumerate(embeddings):
        similarity = util.cos_sim(vector, qurry_embedding).item()

        if similarity > closest_score:
            colsest_index = index
            closest_score = similarity
    return sentence[colsest_index]

def main():
    sentence = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day",
    ]

    qurry= "Today i am greate"
    # closest_sentence = find_closest(qurry, sentence)
    # print(closest_sentence)

    embeddings = model.encode(sentence)
    qurry_embedding = model.encode(qurry)

    result = util.semantic_search(qurry_embedding, embeddings, top_k=2)
    print(result)

if __name__ == '__main__': 
    main()