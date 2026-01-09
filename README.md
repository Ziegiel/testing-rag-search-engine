# testing-rag-search-engine

> Experimental RAG (Retrieval-Augmented Generation) search engine playground — currently focused on a Python CLI-first workflow.

## What this is

This repository is a small, opinionated sandbox for iterating on a RAG-powered search experience: ingest content, retrieve relevant context, and generate a grounded answer (or a ranked result set).

**Status:** experimental / testing RAG and agentig behavior.

## Key ideas

- **Retrieval**: find relevant chunks/passages for a query (semantic and/or keyword).
- **Augmentation**: pass retrieved context into a prompt as grounded evidence.
- **Generation**: produce an answer (optionally with citations to retrieved chunks).
- **Testing-first iteration**: quickly change retrieval and prompting strategies and compare outcomes.
