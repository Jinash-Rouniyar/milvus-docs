---
id: rerankers-contextualai.md
order: 4
summary: Milvus supports Contextual AI reranker through the `ContextualAIRerankFunction` class. This functionality allows you to score the relevance of query-document pairs effectively.
title: Rerankers Contextual AI
---

# Contextual AI

Milvus supports Contextual AI reranker through the PyMilvus model library `ContextualAIRerankFunction`. This reranker can follow instructions (e.g., recency, document type) and supports multilingual inputs.

To use this feature, install PyMilvus and the model extra:

```bash
pip install --upgrade pymilvus
pip install "pymilvus[model]"
```

Then, instantiate the `ContextualAIRerankFunction`. The `instruction` parameter enables instruction-following reranking, allowing you to customize ranking behavior beyond simple relevance:

```python
from pymilvus.model.reranker import ContextualAIRerankFunction

# Define the rerank function with instruction-following capability
contextualai_rf = ContextualAIRerankFunction(
    model_name="ctxl-rerank-v2-instruct-multilingual",
    api_key=CONTEXTUAL_API_KEY,  # Or set CONTEXTUAL_API_KEY environment variable
    instruction="Prioritize recent documents and technical accuracy"  # Optional: custom instruction for ranking
)
```

**Parameters**:

- `model_name` (*string*)

    The name of the Contextual AI reranker model to use. Defaults to `ctxl-rerank-v2-instruct-multilingual`. For a list of available models, refer to [Contextual AI rerank documentation](https://contextual.ai/rerank/).

- `api_key` (*string*)

    The API key for accessing the Contextual AI API. If not provided, the system will look for the `CONTEXTUAL_API_KEY` environment variable. For information on how to create an API key, refer to [Contextual AI documentation](https://docs.contextual.ai/user-guides/beginner-guide#get-your-api-key).

- `instruction` (*string*, optional)

    **Custom instruction for instruction-following reranking.** This is a key feature of Contextual AI reranker that allows you to guide the ranking behavior beyond simple relevance. The model evaluates documents for relevance to the query first, then applies the instruction as a secondary ranking criterion. Examples include prioritizing recent documents (e.g., "Prioritize documents from 2024 and 2023"), specific document types (e.g., "Focus on technical documentation"), or metadata attributes (e.g., "Prioritize internal documents over external sources").

Then, use the following code to rerank documents based on the query. The example below demonstrates instruction-following reranking by prioritizing recent documents:

```python
query = "What event in 1956 marked the official birth of artificial intelligence as a discipline?"

documents = [
    "In 1950, Alan Turing published his seminal paper, 'Computing Machinery and Intelligence,' proposing the Turing Test as a criterion of intelligence, a foundational concept in the philosophy and development of artificial intelligence.",
    "The Dartmouth Conference in 1956 is considered the birthplace of artificial intelligence as a field; here, John McCarthy and others coined the term 'artificial intelligence' and laid out its basic goals.",
    "In 1951, British mathematician and computer scientist Alan Turing also developed the first program designed to play chess, demonstrating an early example of AI in game strategy.",
    "The invention of the Logic Theorist by Allen Newell, Herbert A. Simon, and Cliff Shaw in 1955 marked the creation of the first true AI program, which was capable of solving logic problems, akin to proving mathematical theorems."
]

results = contextualai_rf(
    query=query,
    documents=documents,
    top_k=3,
)

for result in results:
    print(f"Index: {result.index}")
    print(f"Score: {result.score:.6f}")
    # Note: Contextual AI API does not return document text in the response
    print(f"Original document: {documents[result.index][:100]}...\n")
```

The expected output is similar to the following:

```python
Index: 1
Score: 0.980000
Original document: The Dartmouth Conference in 1956 is considered the birthplace of artificial intelligence as a field; here, John McCarthy and others coined the term 'artificial intelligence' and laid out its basic goals....

Index: 3
Score: 0.860000
Original document: The invention of the Logic Theorist by Allen Newell, Herbert A. Simon, and Cliff Shaw in 1955 marked the creation of the first true AI program, which was capable of solving logic problems, akin to proving mathematical theorems....

Index: 0
Score: 0.350000
Original document: In 1950, Alan Turing published his seminal paper, 'Computing Machinery and Intelligence,' proposing the Turing Test as a criterion of intelligence, a foundational concept in the philosophy and development of artificial intelligence....
```

**Note:** The instruction-following capability allows Contextual AI reranker to consider custom ranking criteria in addition to query relevance. When an instruction is provided, the reranker first evaluates relevance, then applies the instruction to further refine the ranking. You can use instructions to prioritize by recency, document type, source credibility, or any other custom criterion that fits your use case.


