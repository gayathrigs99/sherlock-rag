# MP2 Reflection

## What worked

Paragraph-aware chunking gave me 86 chunks across the five stories, with a fairly even 15–20 chunks per source. That was a useful sanity check: the chunking stage completed and the output stayed within the expected range before I moved on to the vector store.

After resolving the initial Qdrant connection problem, I ran the validation questions successfully. The answers cited relevant sections from the expected stories, with response latencies of about 2.9–3.6 seconds. This confirmed that retrieval and answer generation were working end to end, though the answers still needed a factual review.

## What didn't work

The first ingestion attempt failed at the Qdrant connection step with `Connection refused`. Corpus loading and chunking had succeeded, but Qdrant was not reachable at the configured endpoint. I resolved the connection issue and later completed validation, but the failure was only surfaced after preprocessing, which made it less actionable than it needed to be. I also noticed a factual error in the answer to question 4: residue on the press supports the counterfeiting explanation, but Holmes located the house using the distance from Eyford station and the report of a fire at Beechmoor.

## What I'd change

I would validate the Qdrant endpoint before loading and chunking the corpus, and fail with a concise message that distinguishes an unavailable service from a misconfigured endpoint. I would also add a smoke test after ingestion—such as checking the collection and point count—so the command verifies that data was actually written. Finally, I would review answers against the retrieved excerpts, especially when a question asks for more than one fact, to catch errors like the location reasoning in question 4.

## One surprise

The pipeline’s progress output made it easy to see that preprocessing and persistence are separate failure boundaries. Seeing all five documents chunk successfully was reassuring, but it did not mean the RAG index was ready. The later validation run confirmed the end-to-end flow, while also showing that successful retrieval and plausible citations do not guarantee every detail in a generated answer is correct.


Github Repository link: https://github.com/gayathrigs99/sherlock-rag