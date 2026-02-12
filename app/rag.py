import faiss
import numpy as np
from openai import OpenAI
from app.config import OPENAI_API_KEY

client = OpenAI(api_key=OPENAI_API_KEY)

documents = [
    "Kubernetes uses etcd as its key-value store.",
    "Azure App Service supports private endpoints.",
    "Terraform uses HCL language."
]

def embed_text(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return np.array(response.data[0].embedding)

# Build vector index
embeddings = [embed_text(doc) for doc in documents]
dimension = len(embeddings[0])
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

def query_rag(question):
    query_embedding = embed_text(question)
    D, I = index.search(np.array([query_embedding]), k=2)
    context = " ".join([documents[i] for i in I[0]])

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": "Answer only from the given context."},
            {"role": "user", "content": f"Context: {context}\nQuestion: {question}"}
        ]
    )

    return response.choices[0].message.content
