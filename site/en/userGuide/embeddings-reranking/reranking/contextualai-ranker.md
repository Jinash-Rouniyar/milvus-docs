---
id: contextualai-ranker.md
title: "Contextual AI Ranker"
summary: "The Contextual AI Ranker leverages Contextual AI's instruction-following rerankers to enhance search relevance through semantic reranking. It provides advanced reranking capabilities with customizable instructions and multilingual support for diverse content types."
beta: Milvus 2.6.x
---

# Contextual AI Ranker

The Contextual AI Ranker leverages [Contextual AI's](https://contextual.ai/) instruction-following rerankers to enhance search relevance through semantic reranking. It provides advanced reranking capabilities with customizable instructions and multilingual support for diverse content types.

Contextual AI Ranker is particularly valuable for applications requiring:

- Instruction-following reranking with customizable ranking criteria (e.g., recency, document type, source)

- Multilingual support for global content platforms and diverse language requirements

- Metadata-aware reranking that considers document context and attributes

- Advanced semantic understanding with models trained for instruction-following tasks

## Prerequisites

Before implementing Contextual AI Ranker in Milvus, ensure you have:

- A Milvus collection with a `VARCHAR` field containing the text to be reranked

- A valid Contextual AI API key with access to reranking models. Sign up at [Contextual AI's platform](https://contextual.ai/) to obtain your API credentials. You can either:

    - Set the `MILVUS_CONTEXTUAL_AI_API_KEY` environment variable, or

    - Specify the API key directly in the `credential` of the [ranker configuration](contextualai-ranker.md#Create-a-Contextual-AI-ranker-function)

## Create a Contextual AI ranker function

To use Contextual AI Ranker in your Milvus application, create a Function object that specifies how the reranking should operate. This function will be passed to Milvus search operations to enhance result ranking.

<div class="multipleCode">
    <a href="#python">Python</a>
    <a href="#java">Java</a>
    <a href="#javascript">NodeJS</a>
    <a href="#go">Go</a>
    <a href="#bash">cURL</a>
</div>

```python
from pymilvus import MilvusClient, Function, FunctionType

# Connect to your Milvus server
client = MilvusClient(
    uri="http://localhost:19530"  # Replace with your Milvus server URI
)

# Configure Contextual AI Ranker
contextualai_ranker = Function(
    name="contextualai_semantic_ranker",     # Unique identifier for your ranker
    input_field_names=["document"],          # VARCHAR field containing text to rerank
    function_type=FunctionType.RERANK,       # Must be RERANK for reranking functions
    params={
        "reranker": "model",                 # Enables model-based reranking
        "provider": "contextualai",          # Specifies Contextual AI as the service provider
        "model_name": "ctxl-rerank-v2-instruct-multilingual", # Contextual AI rerank model to use
        "queries": ["renewable energy developments"], # Query text for relevance evaluation
        "instruction": "Prioritize recent documents and technical accuracy", # Optional: custom ranking instruction
        "top_n": 10,                         # Optional: number of top results to return
        "max_client_batch_size": 128,        # Optional: batch size for model service requests (default: 128)
        # "credential": "your-contextual-api-key" # Optional: authentication credential for Contextual AI API
    }
)
```

```java
// java
```

```javascript
// nodejs
```

```go
// go
```

```bash
# restful
```

### Contextual AI ranker-specific parameters

The following parameters are specific to the Contextual AI ranker:

<table>
   <tr>
     <th><p><strong>Parameter</strong></p></th>
     <th><p><strong>Required?</strong></p></th>
     <th><p><strong>Description</strong></p></th>
     <th><p><strong>Value / Example</strong></p></th>
   </tr>
   <tr>
     <td><p><code>reranker</code></p></td>
     <td><p>Yes</p></td>
     <td><p>Must be set to <code>"model"</code> to enable model reranking.</p></td>
     <td><p><code>"model"</code></p></td>
   </tr>
   <tr>
     <td><p><code>provider</code></p></td>
     <td><p>Yes</p></td>
     <td><p>The model service provider to use for reranking.</p></td>
     <td><p><code>"contextualai"</code></p></td>
   </tr>
   <tr>
     <td><p><code>model_name</code></p></td>
     <td><p>Yes</p></td>
     <td><p>The Contextual AI rerank model to use from supported models on Contextual AI platform.
 For a list of rerank models available, refer to <a href="https://contextual.ai/rerank/">Contextual AI documentation</a>.</p></td>
     <td><p><code>"ctxl-rerank-v2-instruct-multilingual"</code>, <code>"ctxl-rerank-v2-instruct-multilingual-mini"</code>, <code>"ctxl-rerank-v1-instruct"</code></p></td>
   </tr>
   <tr>
     <td><p><code>queries</code></p></td>
     <td><p>Yes</p></td>
     <td><p>List of query strings used by the rerank model to calculate relevance scores. The number of query strings must match exactly the number of queries in your search operation (even when using query vectors instead of text), otherwise an error will be reported.</p></td>
     <td><p><em>["search query"]</em></p></td>
   </tr>
   <tr>
     <td><p><code>instruction</code></p></td>
     <td><p>No</p></td>
     <td><p>Custom instruction for the reranker to follow when ranking documents. The model evaluates documents for relevance to the query first, then applies the instruction as a secondary ranking criterion. Examples include prioritizing recent documents, specific document types, or metadata attributes.</p></td>
     <td><p><em>"Prioritize recent documents and technical accuracy"</em>, <em>"Focus on internal documents over external sources"</em></p></td>
   </tr>
   <tr>
     <td><p><code>top_n</code></p></td>
     <td><p>No</p></td>
     <td><p>Number of top-ranked results to return from the reranker. If not specified, all documents are returned in ranked order.</p></td>
     <td><p><code>10</code>, <code>5</code></p></td>
   </tr>
   <tr>
     <td><p><code>max_client_batch_size</code></p></td>
     <td><p>No</p></td>
     <td><p>Since model services may not process all data at once, this sets the batch size for accessing the model service in multiple requests.</p></td>
     <td><p><code>128</code> (default)</p></td>
   </tr>
   <tr>
     <td><p><code>credential</code></p></td>
     <td><p>No</p></td>
     <td><p>Authentication credential for accessing Contextual AI API services. If not specified, the system will look for the <code>MILVUS_CONTEXTUAL_AI_API_KEY</code> environment variable.</p></td>
     <td><p><em>"your-contextual-api-key"</em></p></td>
   </tr>
</table>

<div class="alert note">

For general parameters shared across all model rankers (e.g., `provider`, `queries`), refer to [Create a model ranker](model-ranker-overview.md#Create-a-model-ranker).

</div>

## Apply to standard vector search

To apply Contextual AI Ranker to a standard vector search:

<div class="multipleCode">
    <a href="#python">Python</a>
    <a href="#java">Java</a>
    <a href="#javascript">NodeJS</a>
    <a href="#go">Go</a>
    <a href="#bash">cURL</a>
</div>

```python
# Execute search with Contextual AI reranking
results = client.search(
    collection_name="your_collection",
    data=["AI Research Progress", "What is AI"],  # Search queries
    anns_field="dense_vector",                   # Vector field to search
    limit=5,                                     # Number of results to return
    output_fields=["document"],                  # Include text field for reranking
    #  highlight-next-line
    ranker=contextualai_ranker,                 # Apply Contextual AI reranking
    consistency_level="Bounded"
)
```

```java
// java
```

```javascript
// nodejs
```

```go
// go
```

```bash
# restful
```

## Apply to hybrid search

Contextual AI Ranker can also be used with hybrid search to combine dense and sparse retrieval methods:

<div class="multipleCode">
    <a href="#python">Python</a>
    <a href="#java">Java</a>
    <a href="#javascript">NodeJS</a>
    <a href="#go">Go</a>
    <a href="#bash">cURL</a>
</div>

```python
from pymilvus import AnnSearchRequest

# Configure dense vector search
dense_search = AnnSearchRequest(
    data=["AI Research Progress", "What is AI"],
    anns_field="dense_vector",
    param={},
    limit=5
)

# Configure sparse vector search  
sparse_search = AnnSearchRequest(
    data=["AI Research Progress", "What is AI"],
    anns_field="sparse_vector", 
    param={},
    limit=5
)

# Execute hybrid search with Contextual AI reranker
hybrid_results = client.hybrid_search(
    collection_name="your_collection",
    [dense_search, sparse_search],              # Multiple search requests
    #  highlight-next-line
    ranker=contextualai_ranker,                # Apply Contextual AI reranker to combined results
    limit=5,                                    # Final number of results
    output_fields=["document"]
)
```

```java
// java
```

```javascript
// nodejs
```

```go
// go
```

```bash
# restful
```

## Advanced usage with custom instructions

Contextual AI Ranker supports advanced instruction-following capabilities. Here are some examples of effective instructions:

### Recency-based ranking
```python
contextualai_ranker = Function(
    name="recent_docs_ranker",
    input_field_names=["document"],
    function_type=FunctionType.RERANK,
    params={
        "reranker": "model",
        "provider": "contextualai",
        "model_name": "ctxl-rerank-v2-instruct-multilingual",
        "queries": ["machine learning trends"],
        "instruction": "Prioritize documents from 2024 and 2023. Weight recent developments higher than older research."
    }
)
```

### Document type prioritization
```python
contextualai_ranker = Function(
    name="technical_docs_ranker",
    input_field_names=["document"],
    function_type=FunctionType.RERANK,
    params={
        "reranker": "model",
        "provider": "contextualai",
        "model_name": "ctxl-rerank-v2-instruct-multilingual",
        "queries": ["database optimization"],
        "instruction": "Prioritize technical documentation and implementation guides over general articles. Focus on actionable insights."
    }
)
```

### Source-based ranking
```python
contextualai_ranker = Function(
    name="source_priority_ranker",
    input_field_names=["document"],
    function_type=FunctionType.RERANK,
    params={
        "reranker": "model",
        "provider": "contextualai",
        "model_name": "ctxl-rerank-v2-instruct-multilingual",
        "queries": ["cloud computing best practices"],
        "instruction": "Prioritize content from official cloud provider documentation and established technology companies over blog posts."
    }
)
```
