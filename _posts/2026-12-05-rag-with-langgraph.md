---
layout: post
title: "RAG with LangGraph: Grounding LLM Answers in Your Own Documents"
subtitle: "From embeddings and semantic search to a conversational LangGraph pipeline that rewrites the query, retrieves, cites its sources and remembers."
date: 2026-12-05
categories: ai python langchain
tags: [RAG, LangGraph, ChromaDB, Embeddings, Vector Search, Semantic Search, Tutorial]
cover_image: /assets/images/rag-langgraph-cover.png
description: "A technical walkthrough of Retrieval-Augmented Generation: semantic search, embeddings, vector stores and hallucination, then a two-notebook implementation with ChromaDB, OpenAI and LangGraph."
---

## Introduction

In earlier posts we looked at [sparse and dense vectors](https://krishnamohan-seelam.github.io/my-blog/mongodb/vector-search/nlp/2026/04/29/Sparse%20and%20DenseVectors.html) and at [running vector search queries in MongoDB Atlas](https://krishnamohan-seelam.github.io/my-blog/mongodb/python/vector-search/2026/05/03/MongoDB_VectorSearch_Query_Tutorial.html). Both posts stopped at *finding* similar documents. This post covers what comes next: handing those documents to a Large Language Model so that it answers from **your** data and not from memory.

Here is the problem in concrete terms. Suppose you ask a general-purpose LLM: *"What does **The Python Journeyman** say about iterators, and on which page?"* The model has no reliable access to that 428-page book. It may still give a fluent answer with a confident page number, and that answer may be wrong. This is the **hallucination** problem. For any system that answers questions over internal documentation, policies, tickets or contracts, it is the main thing standing between a demo and something people can trust.

**Retrieval-Augmented Generation (RAG)** solves this with a simple contract: *retrieve the relevant passages first, then ask the LLM to answer only from them, and cite them.* In this post we will:

1. Build the concepts from the ground up: hallucination, embeddings, semantic search, vector stores and the RAG pattern.
2. Walk through a two-notebook implementation:
   - **`RAG_Ingestion.ipynb`** loads a PDF, cleans and chunks it, embeds the chunks with OpenAI and persists them in **ChromaDB**.
   - **`RAG_Model.ipynb`** is a **LangGraph** workflow that rewrites follow-up questions, retrieves the relevant chunks, generates a grounded and cited answer with `gpt-4o-mini`, and keeps both chat memory and long-term memory.
3. Cover what changes in production, and where RAG falls short.

> 💡 **Source code:** both notebooks are on GitHub at [krishnamohan-seelam/building_agents/Notebooks](https://github.com/krishnamohan-seelam/building_agents/tree/main/Notebooks).

---

## Key Concepts

### LLM Hallucination

An LLM is trained to predict the **next most likely token** from patterns learned on its training data. It has no built-in notion of "I don't know". When a question falls outside what it learned, it still produces the most plausible continuation, and *plausible* is not the same as *true*.

| Cause | What happens | Example |
|---|---|---|
| **Knowledge cutoff** | The model has never seen events after its training date | Asking about a library release from last month |
| **Private data** | The model has never seen your internal documents | "What is our refund policy for enterprise plans?" |
| **Long-tail facts** | Rare facts are weakly represented in the weights | Exact page numbers, clause numbers, config values |
| **No grounding signal** | Nothing tells the model to prefer "unknown" over a guess | It invents a plausible citation |

Two remedies are often proposed. **Fine-tuning** changes the model's weights. It is good for teaching *style or domain behaviour*, but it is expensive to repeat whenever the data changes, and it still gives you no citations. **Stuffing everything into the prompt** fails on cost, latency and context-window limits: a 428-page book will not fit, and even when a document does fit, models pay less attention to information buried in the middle of a long context.

RAG takes a third path. It keeps the knowledge **outside** the model and fetches only the few passages that matter for each question.

### Embeddings

An **embedding** is a fixed-length vector of floating-point numbers that represents the *meaning* of a piece of text. An embedding model is trained so that texts with similar meaning end up close to each other in that vector space, and unrelated texts end up far apart.

In our example every chunk of the book and every user question is converted by OpenAI's `text-embedding-3-small` into a **1536-dimensional** dense vector. You cannot read a dimension the way you can read a TF-IDF term weight. Meaning is spread across all dimensions, which is exactly what lets embeddings capture synonyms and paraphrases.

| Aspect | Sparse vectors (TF-IDF / BM25) | Dense vectors (embeddings) |
|---|---|---|
| **Dimensions** | Vocabulary size (tens of thousands), mostly zeros | Fixed and small (for example 1536), all non-zero |
| **Captures** | Exact term overlap | Semantic similarity, synonyms, paraphrase |
| **Strength** | Product codes, names, rare keywords | Natural-language questions |
| **Weakness** | "car" and "automobile" don't match | Can miss exact identifiers |
| **Produced by** | Counting statistics | A trained neural encoder |

### Semantic Search

**Semantic search** means retrieving documents by *meaning* rather than by matching keywords. It has three steps:

1. Embed the query with the **same** model that embedded the documents.
2. Measure how close the query vector is to every stored vector.
3. Return the **top-k** closest documents.

Closeness is usually measured with **cosine similarity**, the cosine of the angle between two vectors: 1.0 means they point in the same direction (same meaning), and values near 0 mean they are unrelated.

<img src="{{ site.baseurl }}/assets/rag_semantic_search.svg"
     alt="Embedding space with clusters for iteration, decorators and exceptions; a query with no shared keywords lands next to the iteration chunks, and text is converted into a 1536-dimension vector compared with cosine similarity"
     style="width: 80vw; max-width: 760px; position: relative; left: 50%;
            transform: translateX(-50%); border-radius: 8px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.15);" />

The diagram shows why this matters. A user who asks *"How do I loop over my own object?"* never types the word "iterator", so keyword search would struggle. In embedding space, though, the question lands right next to the chunks about `__iter__()`, `__next__()` and `StopIteration`, and those are the chunks that come back.

> 💡 **Distance vs similarity:** Chroma's default distance metric is squared L2 (Euclidean), not cosine. OpenAI embeddings are normalised to unit length, and for unit vectors, ranking by L2 distance gives exactly the same order as ranking by cosine similarity. That is why the example works well without any extra configuration.

### Vector Store

Comparing a query against every stored vector (exact **k-nearest-neighbour**, KNN) costs time proportional to the size of the collection. That is fine for 601 chunks and too slow for 100 million. A **vector store**, or vector database, solves this with an **Approximate Nearest Neighbour (ANN)** index, most commonly **HNSW** (Hierarchical Navigable Small World). HNSW builds a layered proximity graph: the top layers act as "express lanes" that get the search near the right region quickly, and the lower layers refine the result. You give up a tiny amount of recall in exchange for search time that grows roughly logarithmically with the collection size.

A vector store record usually holds four things:

| Field | Purpose | In our example |
|---|---|---|
| **id** | Stable identity, used for upserts and deletes | A `uuid5` of path, page and start offset |
| **embedding** | The vector that gets searched | 1536 floats from `text-embedding-3-small` |
| **document** | The original text sent to the LLM | A chunk of up to 1500 characters |
| **metadata** | Filtering, citations, provenance | `source`, `page_number`, `start_index` |

### The RAG Pattern

RAG combines everything above into two pipelines that run at different times:

<img src="{{ site.baseurl }}/assets/rag_concept.svg"
     alt="RAG pattern: offline indexing turns documents into chunks, embeddings and a vector store; online, the question is embedded, similar chunks are retrieved into an augmented prompt, and the LLM returns a grounded answer with citations. Without retrieval the LLM relies on parametric memory and may hallucinate."
     style="width: 80vw; max-width: 760px; position: relative; left: 50%;
            transform: translateX(-50%); border-radius: 8px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.15);" />

- **Offline indexing** runs once per corpus, or whenever the documents change: load, chunk, embed, store.
- **The online query** runs for every question:
  - **Retrieve:** embed the question and pull the top-k chunks.
  - **Augment:** build a prompt containing instructions, the retrieved context and the question.
  - **Generate:** the LLM answers from that context, with citations.

The dashed red path is what happens *without* RAG: the question goes straight to the LLM, which can only draw on what it memorised during training.

| Approach | Fresh / private data | Citations | Cost to update | Typical use |
|---|---|---|---|---|
| **Plain LLM** | ✗ | ✗ | – | General knowledge, drafting |
| **Long-context stuffing** | ✓ (if it fits) | Weak | Low | One or two short documents |
| **Fine-tuning** | Partial (frozen at training time) | ✗ | High (retrain) | Tone, format, domain behaviour |
| **RAG** | ✓ | ✓ | Low (re-index changed docs) | Q&A over documentation and knowledge bases |

---

## Libraries Used and What ChromaDB Is

### Libraries

| Library | Role in the example | Used in |
|---|---|---|
| **`langchain-community`** | `PyMuPDFLoader`, which turns each PDF page into a LangChain `Document` with page metadata | Ingestion |
| **`pymupdf`** | The PDF parsing engine behind `PyMuPDFLoader` | Ingestion |
| **`langchain-text-splitters`** | `RecursiveCharacterTextSplitter`, which splits pages into overlapping chunks | Ingestion |
| **`langchain-openai`** | `OpenAIEmbeddings` (`text-embedding-3-small`) and `ChatOpenAI` (`gpt-4o-mini`) | Both |
| **`langchain-chroma`** | The `Chroma` vector-store wrapper and `.as_retriever()` | Both |
| **`chromadb`** | The vector database underneath the wrapper | Both |
| **`langchain-core`** | Messages (`HumanMessage`, `SystemMessage`), `RunnableConfig` | Model |
| **`langgraph`** | `StateGraph`, `MessagesState`, `InMemorySaver` checkpointer, `InMemoryStore` | Model |
| **`python-dotenv`** | Loads `OPENAI_API_KEY` from `.env` | Both |

**`requirements.txt`**:
```text
langchain-core>=1.0
langchain-community
langchain-text-splitters
langchain-openai
langchain-chroma
chromadb
pymupdf
langgraph
python-dotenv
```

**`.env`**:
```bash
OPENAI_API_KEY=sk-...
```

> ⚠️ **Version note:** the notebooks access message text through the `.text` **property** (`messages[-1].text`), which is the `langchain-core` 1.x API. On older 0.3.x releases `text` was a method, so use a 1.x release.

### What Is ChromaDB?

**Chroma** is an open-source vector database, licensed under Apache 2.0, built for AI applications. It stores embeddings together with their documents and metadata and lets you query them by similarity. Its main appeal is how little setup it needs: `pip install chromadb` and you have a working vector store, with no server or schema required.

| Concept | Meaning | In our example |
|---|---|---|
| **Client modes** | In-memory (ephemeral), persistent (on local disk), HTTP client/server, or the managed Chroma Cloud | Persistent, via `persist_directory` |
| **Collection** | A named set of records, similar to a table | `python_journeyman` |
| **Record** | id + embedding + document + metadata | One per chunk (601 total) |
| **Index** | HNSW, for approximate nearest-neighbour search | Created automatically |
| **Distance** | Configurable: `l2` (default), `cosine`, `ip` | Default `l2` (equivalent to cosine on unit vectors) |
| **Embedding function** | Chroma can embed for you, or you pass vectors in | LangChain's `OpenAIEmbeddings` embeds before storing |

**Why Chroma fits this example:** it runs embedded inside the notebook process, persists to a folder (`chroma_db/`) that the second notebook can reopen, and integrates natively with LangChain through `langchain-chroma`. For millions of vectors, multi-tenant access control, or hybrid search in the same engine as your operational data, you would look at a server deployment, Chroma Cloud, or a managed alternative such as MongoDB Atlas Vector Search, pgvector, Qdrant or Pinecone.

---

## How the Example Is Designed

The example splits RAG into **two notebooks with one shared artifact**: a persisted Chroma collection. Both notebooks use **OpenAI** models, `text-embedding-3-small` for embeddings and `gpt-4o-mini` for generation, so there is a single API key and a single provider to configure.

<img src="{{ site.baseurl }}/assets/rag_system_architecture.svg"
     alt="System architecture: RAG_Ingestion.ipynb loads, cleans, splits, embeds and writes 601 chunks to a Chroma collection; RAG_Model.ipynb reads the collection at query time through a LangGraph rewrite-retrieve-generate graph on gpt-4o-mini and returns answers with page citations"
     style="width: 80vw; max-width: 760px; position: relative; left: 50%;
            transform: translateX(-50%); border-radius: 8px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.15);" />

#### Why two notebooks?

| Concern | `RAG_Ingestion.ipynb` | `RAG_Model.ipynb` |
|---|---|---|
| **When it runs** | Once, or when the source document changes | For every question |
| **Cost profile** | One-off embedding of the whole corpus | One query embedding plus one or two LLM calls per question |
| **OpenAI models** | `text-embedding-3-small` | `text-embedding-3-small` (queries, memory) and `gpt-4o-mini` (rewrite, answer) |
| **Output** | `chroma_db/` on disk | A grounded answer with `[page N]` citations |
| **Failure mode it guards against** | Duplicate chunks on re-runs (deterministic ids) | Querying an empty store (`assert` on startup) |

Separating the two is the same split you would use in production, where ingestion is a batch or event-driven job and querying is a low-latency service. Keeping them in separate notebooks makes that boundary explicit from the start.

#### The contract between the notebooks

The two notebooks share no Python objects. They agree on three values, and all three must match:

1. **The same embedding model** (`text-embedding-3-small`, 1536 dimensions). Question vectors must live in the same space as chunk vectors. If you embed queries with a different model, the distances become meaningless and retrieval quietly returns irrelevant chunks. There is no error message to warn you.
2. **The same collection name** (`python_journeyman`).
3. **The same persist directory** (`chroma_db/` next to the notebooks).

> ⚠️ **Gotcha:** if you ever change the embedding model, delete `chroma_db/` and re-run ingestion. Mixing vectors from two models in one collection is a silent failure.

#### Provider choice

Using one provider for both embeddings and generation keeps configuration and billing simple. The two roles are still **independent**, though. The embedding model fixes the vector space and is expensive to change, because every chunk has to be re-embedded. The chat model only reads text, so you can swap it for another model at any time without touching the index.

---

## The Ingestion Layer (`RAG_Ingestion.ipynb`)

The ingestion notebook turns a PDF into a searchable Chroma collection. Each stage adds or preserves metadata, so every chunk can later be cited back to its page.

<img src="{{ site.baseurl }}/assets/rag_ingestion_pipeline.svg"
     alt="Ingestion pipeline in six stages: load with PyMuPDFLoader, clean text, enrich with 1-based page numbers, split into 1500-character chunks with 150 overlap, assign deterministic uuid5 ids, embed and store 601 vectors in Chroma"
     style="width: 80vw; max-width: 760px; position: relative; left: 50%;
            transform: translateX(-50%); border-radius: 8px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.15);" />

### Step 1: Imports and Configuration

#### Centralise paths and the collection name

The model notebook needs the same `CHROMA_PATH` and `COLLECTION_NAME`, so they are defined once at the top.

```python
import re
import uuid
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
assert os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY not found"

PDF_PATH = Path.cwd() / "The_Python_Journeyman.pdf"
CHROMA_PATH = Path.cwd() / "chroma_db"
COLLECTION_NAME = "python_journeyman"
```

#### Key Design Decisions

- **Fail fast on missing secrets.** The `assert` stops the notebook before any work is done, rather than failing halfway through embedding.
- **`pathlib` everywhere.** The same code runs on Windows and Linux, which matters because the notebooks were developed on Windows.

### Step 2: Clean the Extracted Text

#### PDF extraction is noisy

PDF text comes out with Windows line endings, non-breaking spaces, stray control characters and runs of blank lines. These waste tokens, add noise to the embeddings, and can confuse the LLM.

```python
def clean_text(text: str) -> str:
    """Remove extraction noise while preserving code indentation."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace(" ", " ")  # Non-breaking space
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
```

#### Key Design Decisions

- **No whitespace collapsing within lines.** This is a Python book, so leading spaces carry meaning in code samples. The function normalises line endings and blank lines but never touches indentation.
- **The control-character regex keeps `\t` (`\x09`), `\n` (`\x0a`) and `\r` (`\x0d`).** It removes only characters that are invisible but still count toward the token total.
- **Collapse three or more newlines into two.** This keeps paragraph boundaries (`\n\n`), which the splitter uses as its first split point.

### Step 3: Load, Clean and Enrich Pages

#### One `Document` per page, with a human page number

`PyMuPDFLoader` returns one LangChain `Document` per page. Its `metadata["page"]` is **0-based**, and citations need the 1-based number a reader would look up.

### Step 4: Split into Overlapping Chunks

#### Chunk size balances precision against context

A whole page is too coarse to retrieve and a single sentence lacks context. `RecursiveCharacterTextSplitter` tries to split at paragraph breaks first, then line breaks, then spaces, so chunks tend to end at natural boundaries.

### Step 5: Deterministic IDs

#### Make ingestion idempotent

Without explicit ids, every re-run of the notebook would insert another copy of the whole book. A **UUIDv5** is a deterministic hash: the same input always yields the same UUID. Steps 3 to 6 all live in one function, shown together in Step 6.

### Step 6: Embed and Persist to Chroma

#### The complete `ingest_content()` function

```python
def ingest_content(pdf_path: Path, chroma_path: Path, collection_name: str) -> Chroma:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path.resolve()}")

    # Step 3: load, clean and enrich pages
    cleaned_pages = []
    for page in PyMuPDFLoader(str(pdf_path)).load():
        page.page_content = clean_text(page.page_content)
        if not page.page_content:
            continue                                   # skip blank pages
        if "page" in page.metadata:
            page.metadata["page_number"] = int(page.metadata["page"]) + 1
        cleaned_pages.append(page)
    print("No of cleaned pages:", len(cleaned_pages))

    # Step 4: split into overlapping chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=150,
        add_start_index=True,                          # records char offset in metadata
    )
    chunks = splitter.split_documents(cleaned_pages)

    # Step 5: deterministic ids -> re-running ingestion does not duplicate chunks
    ids = [
        str(uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"{pdf_path.resolve()}|{chunk.metadata.get('page_number')}|"
            f"{chunk.metadata.get('start_index', index)}",
        ))
        for index, chunk in enumerate(chunks)
    ]

    # Step 6: embed and persist
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
        persist_directory=str(chroma_path),
    )
    vector_store.add_documents(documents=chunks, ids=ids)
    print(f"Added {len(chunks)} chunks from {len(cleaned_pages)} text pages.")
    return vector_store


store = ingest_content(PDF_PATH, CHROMA_PATH, COLLECTION_NAME)
```

```text
No of cleaned pages: 428
Added 601 chunks from 428 text pages.
```

> 🛠️ **A note on the published notebook:** in the version on GitHub, the `print(...)` and the `RecursiveCharacterTextSplitter(...)` constructor are indented inside the `for page` loop, and the id expression uses the global `PDF_PATH` instead of the `pdf_path` argument. The results are the same, but the splitter is rebuilt for every page and the log prints 428 lines. The version above moves both out of the loop and uses the function argument.

#### Key Design Decisions

- **Skipping empty pages** (cover art, blank separators) avoids storing empty vectors that could match anything weakly.
- **`chunk_size=1500` characters** is roughly 350–400 tokens. That is large enough to hold a complete code example and its explanation, and small enough that four chunks fit comfortably in the prompt.
- **`chunk_overlap=150`** (10%) means a sentence cut at a chunk boundary still appears whole in one of the two neighbouring chunks.
- **`add_start_index=True`** stores the character offset of each chunk within its page. That offset is what makes the id unique when one page yields more than one chunk.
- **Id = `uuid5(path | page_number | start_index)`.** `langchain-chroma` performs an *upsert* when ids are supplied, so re-running ingestion overwrites the existing records instead of duplicating them.
- **Embedding happens inside `add_documents`.** The wrapper calls `OpenAIEmbeddings` in batches, then writes ids, vectors, text and metadata to Chroma, which persists to `chroma_db/`.

### Step 7: Sanity-Check Retrieval

#### Verify before building the model layer

Before writing any LLM code, confirm that the retriever returns relevant pages:

```python
retriever = store.as_retriever(search_kwargs={"k": 4})
results = retriever.invoke("What does the book say about Python iterators?")
for result in results:
    print(f"Page {result.metadata.get('page_number')}:")
    print(result.page_content[:500])
```

```text
Page 253:
Chapter 7 - Iterables and Iteration
...
Page 233:
Chapter 7 - Iterables and Iteration
...
```

Both hits come from the "Iterables and Iteration" chapter. Retrieval works on its own, before any LLM is involved. This is the cheapest place to debug a RAG system: **if the right chunks don't come back here, no prompt will fix it later.**

---

## The RAG Model with LangGraph (`RAG_Model.ipynb`)

A single-turn RAG pipeline is just retrieve → prompt → LLM. Real users ask **follow-up questions** ("show me an example of *one*"), expect the assistant to **remember earlier conversations**, and want **citations**. LangGraph gives each of these concerns its own node, an explicit state, and built-in persistence. If you are new to LangGraph, the [workflow agents post](https://krishnamohan-seelam.github.io/my-blog/ai/python/langchain/2026/05/30/langgraph-workflow-agents.html) introduces `StateGraph`, nodes and edges.

<img src="{{ site.baseurl }}/assets/rag_langgraph_model.svg"
     alt="LangGraph RAG model: START, rewrite, retrieve, generate, END inside an InMemorySaver checkpointer; ChatOpenAI gpt-4o-mini serves rewrite and generate; the Chroma retriever feeds retrieve; an InMemoryStore provides long-term memory to generate"
     style="width: 80vw; max-width: 760px; position: relative; left: 50%;
            transform: translateX(-50%); border-radius: 8px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.15);" />

### Step 1: Reopen the Vector Store and Create the Models

#### Re-attach to the persisted collection, with the same embedding model

```python
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

load_dotenv()
assert os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY not found"

CHROMA_PATH = Path.cwd() / "chroma_db"
COLLECTION_NAME = "python_journeyman"

# Must be the same embedding model that was used for ingestion
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=str(CHROMA_PATH),
)
assert vector_store.get()["ids"], "Vector store is empty; run RAG_Ingestion.ipynb first"

retriever = vector_store.as_retriever(search_kwargs={"k": 4})
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Long-term memory shared by all chat threads, searchable by meaning
memory_store = InMemoryStore(index={"embed": embeddings, "dims": 1536})
```

#### Key Design Decisions

- **Startup guard.** If the collection name or path is wrong, Chroma silently creates an *empty* collection. The `assert` turns that silent failure into a clear error message.
- **`k=4`.** Four chunks of about 1500 characters is roughly 1,500 tokens of context: enough to answer most questions without diluting the prompt.
- **`temperature=0`.** For grounded Q&A we want deterministic, conservative output, not creative variation.
- **`InMemoryStore` with an `index`.** Passing an embedding function and its dimensionality turns the store into a small semantic index, so past Q&A pairs can be found *by meaning*. We reuse the same embedding model as the book.

### Step 2: Define the Graph State

#### Extend `MessagesState` with the intermediate RAG values

```python
class RAGState(MessagesState):
    query: str    # standalone search query
    context: str  # retrieved passages
```

#### Key Design Decisions

- **`MessagesState`** provides a `messages` list with LangGraph's `add_messages` reducer, so each node's returned messages are *appended* to the history, not overwritten.
- **`query` and `context` are explicit state fields.** Each node does one job and hands its result to the next through state. That makes every intermediate value visible when you debug or trace the graph, which is much easier than hunting for values hidden in local variables.

### Step 3: The `rewrite` Node — Resolving Follow-Ups

#### Retrieval needs a self-contained query

A follow-up such as *"Show me an example of one."* is meaningless to a vector search: "one" has no semantic content on its own. The rewrite node uses the conversation history to turn it into a standalone query.

```python
def rewrite(state: RAGState):
    """Turn a follow-up such as 'show an example of it' into a standalone query."""
    messages = state["messages"]
    if len(messages) == 1:
        return {"query": messages[-1].text}
    prompt = SystemMessage(
        "Rewrite the last user message as a standalone search query, using the "
        "conversation to resolve references. Reply with the query only."
    )
    return {"query": llm.invoke([prompt, *messages]).text}
```

#### Key Design Decisions

- **No LLM call on the first turn.** The first question has no history to resolve, so it is used as-is. This saves one LLM round-trip per new conversation.
- **"Reply with the query only."** The output goes straight into the retriever, so any extra wording ("Sure! Here's the query: …") would pollute the embedding.
- **This is query rewriting,** one of the standard *query parsing* techniques. Others include named-entity extraction and HyDE (embedding a hypothetical answer instead of the question).

### Step 4: The `retrieve` Node — Building Cited Context

```python
def retrieve(state: RAGState):
    docs = retriever.invoke(state["query"])
    context = "\n\n".join(
        f"[page {d.metadata.get('page_number')}]\n{d.page_content}" for d in docs
    )
    return {"context": context}
```

#### Key Design Decisions

- **The retriever searches with the rewritten `query`, not the raw message.** This is where the rewrite step pays off.
- **Every passage is prefixed with `[page N]`.** The `page_number` metadata, set back in ingestion Step 3, becomes a citation tag that the LLM can copy into its answer. Citations only work if provenance metadata survives the whole pipeline.
- **The node makes no LLM call.** It is pure retrieval, cheap and deterministic, which makes it easy to unit-test on its own.

### Step 5: The `generate` Node — Grounded Answer and Long-Term Memory

```python
def generate(state: RAGState, config: RunnableConfig, *, store: BaseStore):
    namespace = ("memories", config["configurable"].get("user_id", "default_user"))
    question = state["messages"][-1].text
    memories = "\n".join(
        f"Q: {m.value['question']}\nA: {m.value['answer']}"
        for m in store.search(namespace, query=state["query"], limit=3)
    )
    prompt = SystemMessage(
        "Answer questions about the book 'The Python Journeyman' using only the "
        "context below. Cite pages like [page 12]. If the context does not contain "
        "the answer, say you don't know. Questions about earlier chats may be "
        "answered from the past exchanges.\n\nContext:\n" + state["context"]
        + "\n\nPast exchanges:\n" + memories
    )
    answer = llm.invoke([prompt, *state["messages"]])
    store.put(namespace, str(uuid.uuid4()), {"question": question, "answer": answer.text})
    return {"messages": [answer]}
```

#### Anatomy of the grounding prompt

| Instruction | Why it is there |
|---|---|
| *"using only the context below"* | Restricts the model to the retrieved evidence, the core RAG constraint |
| *"Cite pages like [page 12]"* | Makes each claim traceable, and the example shows the exact format |
| *"If the context does not contain the answer, say you don't know"* | Gives the model explicit permission to decline instead of guessing |
| *"Questions about earlier chats may be answered from the past exchanges"* | A narrow exception that lets memory questions bypass the book-only rule |

#### Key Design Decisions

- **LangGraph injects `config` and `store`.** Because the graph is compiled with a store, any node that declares a `store` keyword argument receives it automatically. `config["configurable"]` carries per-call values such as `thread_id` and `user_id`.
- **Memory is namespaced per user:** `("memories", user_id)`. The `ask()` helper below doesn't pass a `user_id`, so all calls share `default_user`. In a multi-user application, you would pass the authenticated user's id.
- **Memory retrieval is semantic.** `store.search(namespace, query=..., limit=3)` returns the three past exchanges whose meaning is closest to the current query, the same mechanism as the book retrieval but over the conversation history.
- **Every exchange is written back** with `store.put(...)` *after* the answer is generated, so the next conversation can recall it.
- **The full message history goes to the LLM** (`[prompt, *state["messages"]]`), so the model sees the current conversation as well as the retrieved context.

### Step 6: Wire and Compile the Graph

```python
builder = StateGraph(RAGState)
builder.add_node("rewrite", rewrite)
builder.add_node("retrieve", retrieve)
builder.add_node("generate", generate)
builder.add_edge(START, "rewrite")
builder.add_edge("rewrite", "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)
graph = builder.compile(checkpointer=InMemorySaver(), store=memory_store)
```

#### Two kinds of memory

The compile call attaches two separate persistence mechanisms. Confusing them is a common source of bugs:

| Aspect | Checkpointer (`InMemorySaver`) | Store (`InMemoryStore`) |
|---|---|---|
| **Memory type** | Short-term (conversation) | Long-term (across conversations) |
| **Keyed by** | `thread_id` | Namespace, here `("memories", user_id)` |
| **What it holds** | The full graph state: `messages`, `query`, `context` | Q&A pairs written explicitly by `generate` |
| **How it is read** | Automatically restored at the start of each `invoke` on that thread | Explicitly, with `store.search(...)` inside a node |
| **Enables** | Follow-ups such as "show me an example of *one*" | "What did I ask you about earlier?" in a **new** thread |
| **Production equivalent** | `SqliteSaver`, `PostgresSaver`, … | `PostgresStore`, `MongoDBStore`, `RedisStore`, … |

#### Key Design Decisions

- **A linear graph, on purpose.** There are no conditional edges and no loops, so the control flow is fully predictable and every run costs the same. LangGraph still earns its place here through typed state, injected persistence and per-node observability. Branching can be added later without restructuring the code, as discussed in Next Steps.
- **Both stores are in-memory.** They are ideal for a notebook and are lost when the kernel restarts.

### Step 7: Run It

#### A thin helper that maps a question to a thread

```python
def ask(question: str, thread_id: str = "default") -> str:
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"messages": [HumanMessage(question)]}, config)
    return result["messages"][-1].text
```

#### Turn 1: a direct question

```python
print(ask("What does the book say about Python iterators?"))
```

```text
Based on the book, here is what is said about Python iterators:

* Definition and Protocol: An iterator is an object that fulfills the iterator protocol [page 253].
* Implementation of __next__(): Iterators must implement __next__(), which is invoked by next(obj) [page 253].
* Termination via StopIteration: ... [page 253].
...
```

*(Output trimmed; the exact wording varies between runs and models.)*

#### Turn 2: a follow-up on the same thread

On the second turn, the follow-up question exercises the checkpointer and the rewrite node:

<img src="{{ site.baseurl }}/assets/rag_followup_sequence.svg"
     alt="Follow-up flow: the checkpointer restores the thread's messages, rewrite resolves 'one' into a standalone iterator query, retrieve returns chunks tagged page 254 and 253, generate searches long-term memory, answers with citations and stores the exchange"
     style="width: 80vw; max-width: 760px; position: relative; left: 50%;
            transform: translateX(-50%); border-radius: 8px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.15);" />

```python
print(ask("Show me an example of one."))  # follow-up uses chat memory
```

```text
Here is a simple example of an iterator class provided in the book [page 254]:

class ExampleIterator:
    ...
    def __next__(self):
        ...
```

The answer cites the page where the example appears. That page was found because `rewrite` turned "one" into an iterator-specific query.

#### Turn 3: a new thread, using long-term memory only

```python
# A new thread has no chat history, so this relies on the memory store
print(ask("What did I ask you about earlier?", thread_id="new"))
```

```text
Earlier, you asked:

1. "Show me an example of one." (asking for an example of an iterator)
2. "What does the book say about Python iterators?"
```

Thread `"new"` starts with an empty message history. The answer comes entirely from `store.search(...)`, which retrieved the earlier Q&A pairs saved under the shared `default_user` namespace.

The notebook ends with a small interactive loop (`while (question := input("You: ")...)`) on a dedicated `chat` thread, so you can keep a conversation going against the book.

---

## How the Design Reduces Hallucination

Each mechanism in the code targets a specific cause of hallucination:

| Mechanism | Where in the code | Hallucination cause it addresses |
|---|---|---|
| **Retrieval of relevant chunks** | `retrieve` node, `k=4` | The model's missing knowledge of a private document |
| **"Use only the context"** instruction | `generate` system prompt | The model filling gaps from its training data |
| **Explicit "say you don't know"** | `generate` system prompt | The lack of any default "unknown" answer |
| **`[page N]` citations** | `retrieve` formatting + prompt | Unverifiable claims; readers can check the source |
| **Query rewriting** | `rewrite` node | Off-topic retrieval for ambiguous follow-ups, which leads to answers from irrelevant context |
| **`temperature=0`** | `ChatOpenAI(...)` | Random sampling of less likely (and less supported) tokens |
| **Clean, overlapping chunks** | Ingestion Steps 2 and 4 | Fragmented or noisy evidence that the model misreads |

> ⚠️ **RAG reduces hallucination but does not eliminate it.** The model can still misread a passage, merge two chunks incorrectly, or cite the wrong page. Grounding and citations make these errors **detectable**; they do not make them impossible.

---

## Production Considerations

The notebooks are deliberately minimal. Before running this design for real users, consider the following.

#### Retrieval quality

- **Hybrid search.** Combine dense vectors with BM25 keyword search and merge the two rankings with **Reciprocal Rank Fusion (RRF)**. This recovers exact matches, such as function names like `__next__` or error codes, that embeddings can miss.
- **Reranking.** Retrieve a wider candidate set (for example k=20) with the fast bi-encoder, then re-score it with a **cross-encoder** and keep the best 4. The cross-encoder reads the query and the chunk together, which is slower but much more precise.
- **Metadata filtering.** Restrict the search by chapter, document version, product or tenant *before* the similarity ranking, using the metadata stored at ingestion time.
- **Chunking strategy.** A fixed 1500-character window is a sensible baseline. Structure-aware chunking (by headings or code blocks) or semantic chunking often retrieves better on technical documents.

#### Evaluation

- **Retriever metrics:** precision@k, recall@k, MRR and MAP@k, measured against a small hand-labelled set of question-to-page pairs.
- **Generator metrics:** faithfulness (is every claim supported by the context?), answer relevance, and citation accuracy. These are usually scored with an LLM as judge, and tools such as Ragas automate them.
- **Evaluate each stage separately.** A bad answer can come from bad retrieval or from bad generation. Scoring them separately tells you which one to fix.

#### State and memory

- Replace `InMemorySaver` with a durable checkpointer (for example `PostgresSaver`) and `InMemoryStore` with a persistent store (for example `PostgresStore` or `MongoDBStore`), so conversations survive restarts and scale across instances.
- **Trim or summarise the message history.** `generate` sends every message to the LLM, so token cost grows with each turn of a long conversation.
- **Pass a real `user_id`.** Otherwise every user's history lands in the shared `default_user` namespace.

#### Operations

- **Observability:** trace each node's inputs and outputs (LangSmith or OpenTelemetry) so you can see the rewritten query, the retrieved pages and the final prompt for any bad answer.
- **Cost and latency:** cache embeddings for repeated queries, batch ingestion, and choose an embedding dimensionality and vector quantisation that fit your storage budget.
- **Incremental re-indexing:** deterministic ids already make upserts idempotent. Add deletion handling for pages or documents that no longer exist.

#### Security

- **Prompt injection through documents.** Retrieved text is untrusted input. A chunk containing "ignore previous instructions…" goes straight into the prompt. Delimit the context clearly and instruct the model to treat it as data only.
- **Access control.** Enforce document-level permissions at retrieval time with metadata filters. The LLM cannot leak a chunk that was never retrieved for that user.

---

## Pitfalls and Limitations of RAG

RAG is the default architecture for document Q&A, but it has real costs and failure modes. It is worth understanding them before you commit to it.

#### 1. The quality ceiling is set by retrieval

The LLM can only be as good as the chunks it receives. If the relevant passage is not in the top-k, the best possible outcome is "I don't know". The more common outcome is a plausible answer assembled from adjacent but irrelevant chunks. Retrieval failures are **silent**: nothing raises an exception when the wrong page comes back.

#### 2. Chunking breaks context

Fixed-size chunks cut through tables, code listings and arguments that span pages. A definition on page 253 and its caveat on page 254 may never be retrieved together. Overlap helps, but it does not remove the problem.

#### 3. Poor fit for global or aggregate questions

Questions such as *"Summarise the whole book"*, *"How many chapters discuss decorators?"* or *"What changed between version 1 and version 2?"* need information spread across the whole corpus. Top-k similarity search retrieves a handful of local fragments and cannot answer these reliably.

#### 4. Embedding-model lock-in

The vector index is tied to the model that produced it. Upgrading or changing the embedding model means **re-embedding the entire corpus**, and mixing models in one collection corrupts retrieval without any visible error.

#### 5. Stale or conflicting sources

RAG faithfully repeats whatever is indexed. Outdated pages, superseded policies or two documents that contradict each other lead to confidently cited but wrong answers, unless ingestion handles versioning and deletion.

#### 6. More moving parts, more latency, more cost

Every question now involves an embedding call, a vector search and one or two LLM calls (rewrite and generate). That adds latency, cost and new places for things to fail, compared with a single LLM call. The vector store also becomes infrastructure you have to operate, back up and secure.

#### 7. Long-term memory can reinforce mistakes

In this design, `generate` writes **every** answer to the store, including wrong ones and "I don't know" responses. Those past exchanges are then fed back into future prompts as "past exchanges", where a wrong answer can be repeated with growing confidence. Production memory needs curation: store only verified answers or extracted facts, and give entries a time-to-live.

#### 8. Evaluation is hard

There is rarely a ground-truth answer set for a private corpus. Building and maintaining labelled question-to-evidence pairs takes real ongoing effort. Without that effort, quality regressions after a chunking or prompt change go unnoticed.

#### 9. Security exposure grows

Indexed documents become an injection channel into the prompt, and a retriever with no access checks can surface confidential content to the wrong user. RAG widens what the model can see, so authorisation has to be designed in from the start.

#### 10. Citations can be wrong too

A `[page N]` tag shows where the context came from. It does not prove the claim is supported by that page. The model can attach a correct citation to an incorrect paraphrase, so high-stakes use cases still need verification.

---

## Conclusion and Next Steps

### Key Takeaways

- **Hallucination is structural.** LLMs predict plausible tokens, and RAG counters this by supplying the evidence and constraining the model to it.
- **Embeddings and semantic search** find passages by meaning, so users don't need to know the document's vocabulary.
- **A vector store** such as ChromaDB makes similarity search fast through ANN indexing (HNSW) and keeps metadata alongside each vector for citations and filtering.
- **Separate ingestion from querying.** The two meet only through a shared contract: the same embedding model, collection name and storage location.
- **Ingestion details matter:** text cleaning that preserves code, overlapping chunks, provenance metadata and deterministic ids for idempotent re-runs.
- **LangGraph structures conversational RAG** as small, testable nodes: `rewrite` resolves follow-ups, `retrieve` builds cited context, and `generate` produces grounded answers. The checkpointer adds short-term memory and the store adds long-term memory.
- **RAG has limits.** It depends on retrieval quality, struggles with global questions, and adds operational and security surface area that must be managed.

### Next Steps

The natural extensions of this pipeline fall into two areas.

**Agentic RAG.** Replace the fixed rewrite → retrieve → generate sequence with an agent that decides *whether* to retrieve, grades the relevance of the retrieved documents, and rewrites and retries the query when the evidence is weak. Related patterns include Corrective RAG and Self-RAG.

- [Build a custom RAG agent with LangGraph](https://docs.langchain.com/oss/python/langgraph/agentic-rag)
- [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511)
- [Corrective Retrieval Augmented Generation (CRAG)](https://arxiv.org/abs/2401.15884)

**RAG evaluation.** Measure retrieval and generation separately with labelled question-to-page pairs, faithfulness and answer-relevance scoring, and tracing.

- [Ragas documentation](https://docs.ragas.io/)
- [LangSmith evaluation](https://docs.smith.langchain.com/evaluation)
- [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)

---

## References

| Resource | URL |
|---|---|
| Example notebooks (`RAG_Ingestion.ipynb`, `RAG_Model.ipynb`) | <https://github.com/krishnamohan-seelam/building_agents/tree/main/Notebooks> |
| Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020) | <https://arxiv.org/abs/2005.11401> |
| LangGraph — Persistence (checkpointers and stores) | <https://docs.langchain.com/oss/python/langgraph/persistence> |
| LangGraph — Stores and semantic search | <https://docs.langchain.com/oss/python/langgraph/stores> |
| Chroma documentation | <https://docs.trychroma.com/> |
| Chroma — Collection and HNSW configuration | <https://docs.trychroma.com/docs/collections/configure> |
| LangChain Chroma integration | <https://docs.langchain.com/oss/python/integrations/vectorstores/chroma> |
| OpenAI embeddings guide | <https://platform.openai.com/docs/guides/embeddings> |
| PyMuPDF documentation | <https://pymupdf.readthedocs.io/> |
| Malkov & Yashunin, *HNSW* (2016) | <https://arxiv.org/abs/1603.09320> |
| DeepLearning.AI — Retrieval Augmented Generation (Coursera) | <https://www.coursera.org/learn/retrieval-augmented-generation-rag> |
| Previous post — Sparse and Dense Vectors in MongoDB Atlas | <https://krishnamohan-seelam.github.io/my-blog/mongodb/vector-search/nlp/2026/04/29/Sparse%20and%20DenseVectors.html> |
| Previous post — From ReAct to LangGraph | <https://krishnamohan-seelam.github.io/my-blog/ai/python/langchain/2026/05/30/langgraph-workflow-agents.html> |
