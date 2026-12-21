# MP2 Reflection

## What worked

Paragraph-aware chunking gave me 86 chunks across the five stories, with a fairly even 15–20 chunks per source. That was a useful sanity check: the chunking stage completed and the output stayed within the expected range before I moved on to the vector store.

## What didn't work

The first ingestion attempt failed at the Qdrant connection step with `Connection refused`. Corpus loading and chunking had succeeded, but Qdrant was not reachable at the configured endpoint, so no successful end-to-end ingestion was confirmed on that attempt. The run did not surface the issue until after preprocessing, which made the failure less actionable than it needed to be.

## What I'd change

I would validate the Qdrant endpoint before loading and chunking the corpus, and fail with a concise message that distinguishes an unavailable local service from a misconfigured cloud endpoint. I would also add a small smoke test after ingestion—such as checking the collection and point count—so the command verifies that data was actually written, not just prepared.

## One surprise

The pipeline’s progress output made it easy to see that preprocessing and persistence are separate failure boundaries. In particular, seeing all five documents chunk successfully was reassuring, but it was not evidence that the RAG index was ready; I’d want the command to report an explicit ingestion success signal after confirming the stored data.
