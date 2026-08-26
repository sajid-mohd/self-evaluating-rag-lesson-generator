# Reference: Retrieval-Augmented Generation (RAG)

This file is the grounding source for the "accurate & grounded" evaluator check.
The generator is instructed to base its lesson on these facts. The evaluator
checks the generated lesson against this document, not against the model's
own unguided memory — that's what makes the "grounded" check meaningful.

To add a new topic, drop a similarly short, factual reference file in this
folder and point `TOPIC_REFERENCE_MAP` in `src/rubric.py` at it. For a fuller
system you would swap this static file for a live retriever (vector DB, web
search, internal docs) — the interface (`get_reference_context(topic)`) is
already written so that swap doesn't touch the rest of the pipeline.

## What RAG is

Retrieval-Augmented Generation is a technique for improving what a large
language model (LLM) can answer by giving it relevant text to read right
before it generates a response, instead of relying only on what it memorized
during training.

## Why it exists / why it matters

- LLMs have a training cutoff: they don't know about anything that happened
  after they were trained, and they don't know about private or internal
  documents they never saw.
- LLMs can "hallucinate": generate confident-sounding answers that are
  factually wrong, especially about specific or obscure information.
- Retraining a large model every time new information appears is slow and
  expensive. RAG lets you update what the system "knows" by updating a
  document store instead, which is fast and cheap by comparison.

## How it works (the core pipeline)

1. **Indexing (done ahead of time):** A collection of documents (PDFs, web
   pages, internal wiki pages, etc.) is split into smaller chunks. Each chunk
   is converted into a numerical vector using an embedding model, and the
   vectors are stored in a vector database.
2. **Retrieval (done at query time):** When a user asks a question, the
   question is also converted into a vector using the same embedding model.
   The system searches the vector database for the stored chunks whose
   vectors are most similar to the question's vector — these are the chunks
   most likely to be relevant.
3. **Augmentation:** The retrieved chunks are inserted into the prompt that
   gets sent to the LLM, usually with an instruction like "answer the
   question using only the information below."
4. **Generation:** The LLM reads the question plus the retrieved context and
   generates an answer grounded in that context, rather than purely from its
   own memorized training data.

## Key terms a beginner needs defined, not assumed

- **Embedding**: a way of representing a piece of text as a list of numbers
  (a vector) that captures its meaning, so that texts with similar meaning
  end up with similar-looking vectors.
- **Vector database**: a database built specifically to store these vectors
  and quickly find the ones most similar to a given query vector.
- **Chunk**: a smaller piece of a larger document, split up so it's a
  manageable size to embed and retrieve individually.
- **Hallucination**: when an LLM generates text that sounds plausible but is
  factually incorrect or made up.

## A good concrete example to use in the lesson

A customer-support chatbot for a software company. Without RAG, the chatbot
only knows what was in its training data, so it can't answer questions about
a feature the company shipped last month. With RAG, the company's latest
help-center articles are indexed into a vector database; when a customer
asks about the new feature, the chatbot retrieves the relevant help article
and uses it to write an accurate, up-to-date answer.
