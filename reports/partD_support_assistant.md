# Part D - Support assistant

## Task 1 - Prompt-engineered ticket triage

### Hardware preflight (actual)

- CPU: 13th Gen Intel(R) Core(TM) i7-13700HX
- Logical processors: 24; Physical cores: 16
- OS: Windows-11-10.0.26300-SP0
- Installed RAM: 15.71 GB; Available RAM at check: 5.75 GB
- Free disk on working drive: 176.21 GB
- Python: 3.12.10; Torch: 2.15.0+cpu; Transformers: 5.27.1
- GPU/CUDA used: no (CPU-only inference).

### Local LLM backend

- Model: `Qwen/Qwen2.5-0.5B-Instruct` (Hugging Face Transformers, local cached weights)
- Model revision: `7ae557604adf67be50417f59c2c2f167def9a775`
- Dtype/device: `float32` / `cpu`; threads set: 4
- Load time: 5.21s; approx parameter memory: 1884.59 MB
- Inference: `model.eval()` + `torch.inference_mode()`, deterministic greedy decoding (`do_sample=False`), `max_new_tokens=48`; no temperature passed; generated tokens decoded excluding prompt tokens.

### Smoke benchmark (non-evaluation tickets)

- Smoke benchmark was not executed in this report rebuild run; see `experiments/partD_triage_smoke.json` for the recorded smoke result.

### Evaluation protocol

- Dataset: `data/tickets.csv` (600 tickets, 6 categories).
- Evaluation sample: `tickets.sample(100, random_state=42)` on original dataset order; same 100 tickets used for both prompts (200 logical evaluations).
- Invalid outputs (malformed JSON / extra keys / invalid label) counted as errors/incorrect and excluded from predicted-class confusion-matrix cells; invalid predictions also count as missed true-class predictions (false negatives) for recall.
- Dataset SHA-256: `11f7b91679eee4b7e5743a83d68dad34a5d821a89e4f4fd7742bbb11409ebac4`
- Zero-shot prompt SHA-256: `6610a3e7ba7618d7c2678ae73281bade3f8dbbad7927fa729a97086a3fe841f8`
- Few-shot prompt SHA-256: `f1b3266c670c485a5319c603fec8af7dbae27d3bc1dc06a13fd4d0a75c7f5d50`

### Few-shot example text-disjointness evidence

The six worked examples (one per category) were selected from rows whose exact `text` does not appear anywhere in the 100-ticket evaluation sample. Asserted by string comparison.

| Category | Example ticket_id | Exact text in evaluation sample? | Distinct unused texts available in category (outside eval texts) |
| --- | ---: | --- | ---: |
| delivery_delay | 21 | NO | 17 |
| refund | 19 | NO | 18 |
| wrong_item | 2 | NO | 14 |
| payment_failure | 4 | NO | 11 |
| food_quality | 5 | NO | 15 |
| account | 8 | NO | 19 |

### Metrics

#### zero_shot

- Accuracy (all 100 tickets; invalid counted incorrect): **0.5300** (53/100)
- Invalid output count/rate: **6 / 0.0600**

Per-class precision/recall (support = true-class count in 100-ticket sample; invalid predictions count toward FN/recall miss):

| Class | Support | TP | FP | FN | Precision | Recall | Invalid (true class) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| delivery_delay | 18 | 16 | 3 | 2 | 0.842105 | 0.888889 | 0 |
| refund | 13 | 0 | 0 | 13 | 0.000000 | 0.000000 | 0 |
| wrong_item | 18 | 14 | 15 | 4 | 0.482759 | 0.777778 | 1 |
| payment_failure | 23 | 18 | 23 | 5 | 0.439024 | 0.782609 | 5 |
| food_quality | 15 | 0 | 0 | 15 | 0.000000 | 0.000000 | 0 |
| account | 13 | 5 | 0 | 8 | 1.000000 | 0.384615 | 0 |

Confusion matrix (rows=true class, cols=predicted class; valid predictions only in cells). Invalid outputs shown separately so row cells + invalid = support.

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account | invalid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| delivery_delay | 16 | 0 | 0 | 2 | 0 | 0 | 0 |
| refund | 0 | 0 | 0 | 13 | 0 | 0 | 0 |
| wrong_item | 3 | 0 | 14 | 0 | 0 | 0 | 1 |
| payment_failure | 0 | 0 | 0 | 18 | 0 | 0 | 5 |
| food_quality | 0 | 0 | 15 | 0 | 0 | 0 | 0 |
| account | 0 | 0 | 0 | 8 | 0 | 5 | 0 |

#### few_shot

- Accuracy (all 100 tickets; invalid counted incorrect): **0.8000** (80/100)
- Invalid output count/rate: **0 / 0.0000**

Per-class precision/recall (support = true-class count in 100-ticket sample; invalid predictions count toward FN/recall miss):

| Class | Support | TP | FP | FN | Precision | Recall | Invalid (true class) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| delivery_delay | 18 | 11 | 0 | 7 | 1.000000 | 0.611111 | 0 |
| refund | 13 | 7 | 0 | 6 | 1.000000 | 0.538462 | 0 |
| wrong_item | 18 | 18 | 6 | 0 | 0.750000 | 1.000000 | 0 |
| payment_failure | 23 | 23 | 10 | 0 | 0.696970 | 1.000000 | 0 |
| food_quality | 15 | 10 | 0 | 5 | 1.000000 | 0.666667 | 0 |
| account | 13 | 11 | 4 | 2 | 0.733333 | 0.846154 | 0 |

Confusion matrix (rows=true class, cols=predicted class; valid predictions only in cells). Invalid outputs shown separately so row cells + invalid = support.

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account | invalid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| delivery_delay | 11 | 0 | 1 | 2 | 0 | 4 | 0 |
| refund | 0 | 7 | 0 | 6 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 | 0 |
| food_quality | 0 | 0 | 5 | 0 | 10 | 0 | 0 |
| account | 0 | 0 | 0 | 2 | 0 | 11 | 0 |

### Few-shot effect (evidence-based)

Few-shot changed accuracy by +0.2700 (0.5300 -> 0.8000) and invalid outputs by -6 (6 -> 0). Per-class recall changes: refund recall +0.538, wrong_item recall +0.222, payment_failure recall +0.217, food_quality recall +0.667, account recall +0.462; declines: delivery_delay recall -0.278.Both prompts were evaluated on the identical 100-ticket sample with the same deterministic decoding settings; differences are attributable to prompt format/examples rather than sampling or decoding randomness.

### Reproducibility

```powershell
.\.venv\Scripts\python.exe scripts\partD_ticket_triage.py
.\.venv\Scripts\python.exe tests\test_ticket_triage.py
```

## Task 2 - Retrieval index

### Corpus preparation

- Loaded **18** policy documents from `data/help_center.json`; all `doc_id` values unique and all policy texts nonempty.
- Every document was indexed as the string `"<doc_id>: <text>"`.
- Category metadata is the two letters immediately following `ZPOL-` in each `doc_id` (e.g., `ZPOL-RF-01` -> `RF`).

| Representation | Maximum character length |
| --- | ---: |
| Original policy text alone | 130 |
| Indexed string `<doc_id>: <text>` | 142 |

### Chunking evidence (recursive character splitter, chunk_size=300)

- Policy-text chunks per document: all single chunks = **True** (max chunks in any document = 1).
- Indexed-string chunks per document: all single chunks = **True** (max chunks in any document = 1).
- Because every text and every indexed string is far shorter than 300 characters, one document is exactly one chunk. These policies are short, self-contained statements; splitting them would separate a rule from its conditions/exceptions and damage retrieval meaning, so no splitting is used.

### Embeddings

- Encoder: `sentence-transformers/all-MiniLM-L6-v2` on CPU, loaded lazily once per process; documents and queries use the same encoder with normalized embeddings.
- Model revision: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- Embedding shape: **(18, 384)**; all values finite: **True**.
- Maximum L2-norm error from 1.0: **1.284e-07** (absolute tolerance 1e-06, relative tolerance 0).

### ChromaDB persistent cosine collection

- Persisted local client under `chroma_store/` (gitignored); collection name `help_center_policies`.
- Cosine distance configured explicitly via collection metadata `{"hnsw:space": "cosine"}` (Chroma default is squared Euclidean).
- Precomputed normalized embeddings were supplied explicitly with `collection.add(embeddings=...)`, so Chroma cannot substitute a different encoder.
- Collection count: **18**; stored ids/texts/category metadata match the corpus: ids=True, texts=True, metadata=True.
- Cosine space active: **True**; collection metadata: `{'hnsw:space': 'cosine'}`.
- Rebuild check: first count=18, second rebuild count=18, duplicate-free=True. Reopened in a fresh persistent client and re-verified: count=18.

### Rebuild command

```powershell
.\.venv\Scripts\python.exe scripts/partD_build_index.py
```

### Metadata-filtered dense query

- Query: `What is the refund policy for a cancelled order?`
- Metadata filter: `{"category": "RF"}` (refund policies only)
- Cosine distance -> similarity conversion: `similarity = 1 - distance`; verified against direct normalized-vector cosine for returned documents (max abs error `2.189e-07`).
- All returned documents satisfy the metadata filter: **True**.

| Rank | doc_id | Distance | Similarity | Direct cosine | Category | Policy text |
| ---: | --- | ---: | ---: | ---: | --- | --- |
| 1 | ZPOL-RF-02 | 0.390375 | 0.609625 | 0.609625 | RF | An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. |
| 2 | ZPOL-RF-03 | 0.401698 | 0.598302 | 0.598302 | RF | An order cancelled after preparation has started receives a refund of at most 50 percent of the food value. |
| 3 | ZPOL-RF-01 | 0.460874 | 0.539126 | 0.539126 | RF | Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app. |

## Task 3 - Retrieval strategies and measurement

### Configuration

- Corpus: **18** policy documents; every retriever indexes the exact string `<doc_id>: <text>`.
- Candidates per retriever: top **10**; all ranks are one-based.
- Dense: `sentence-transformers/all-MiniLM-L6-v2` (revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`), normalized embeddings, Chroma cosine collection `help_center_policies`; actual cosine similarities retained separately from other scores.
- BM25: `rank-bm25` BM25Okapi with k1=1.5, b=0.75; tokenizer `re.findall(r"[a-z0-9]+", text.lower())`; only strictly positive scores are returned.
- Hybrid: reciprocal rank fusion of the dense and BM25 top-10 with k=60: `score = 1/(k + dense_rank) + 1/(k + bm25_rank)`; absent documents contribute zero; ties broken by `doc_id`.
- Cross-encoder: `cross-encoder/ms-marco-MiniLM-L6-v2` (revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`), CPU, lazy inference-only, batch size 8; it reorders only the hybrid top-10 and preserves candidate membership.
- Cross-encoder status: **real inference** (160 query/candidate pairs scored on CPU).

### Rank of the expected policy (top-10, one-based; `miss` if absent)

| # | Question | Expected | Dense | BM25 | Hybrid | Cross-encoder |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 2 | 8 | 3 | 8 |
| 2 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | 1 | 3 | 2 | 1 |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | 5 | miss | 9 | 6 |
| 6 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| 8 | I want all my personal data erased | ZPOL-AC-01 | 1 | miss | 1 | 1 |
| 9 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | 1 | miss | 8 | 1 |
| 11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| 12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| 14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

### Metrics (all 16 questions; misses contribute zero to MRR)

| Retriever | Hit@3 | Hit Rate@3 | MRR | Hits (in top 10) | Misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense (cosine) | 13/16 | 0.812500 | 0.810417 | 16 | 0 |
| BM25 | 12/16 | 0.750000 | 0.622396 | 13 | 3 |
| Hybrid (RRF k=60) | 14/16 | 0.875000 | 0.743924 | 16 | 0 |
| Cross-encoder rerank | 14/16 | 0.875000 | 0.861979 | 16 | 0 |

Numerical consistency from the rank table: dense: hit@3=13/16, reciprocal-sum=12.966667; bm25: hit@3=12/16, reciprocal-sum=9.958333; hybrid: hit@3=14/16, reciprocal-sum=11.902778.

### Failure analyses

**Failure 1: The delivery partner is not picking up calls** (expected `ZPOL-DL-02`)

- Ranks: dense=5, bm25=miss, hybrid=9, cross_encoder=6. Expected policy text: "If the rider cannot be reached for 10 minutes, support re-assigns the order to a new rider and informs the customer.".
- Shared query/policy tokens: ['the']; quoted terms absent from the policy: none.
- Cause: missing exact term / vocabulary mismatch; top dense result `ZPOL-SF-01`, top BM25 result `ZPOL-PY-02`.
- Outcome: a query rewrite or synonym/alias list would be required; none of the four retrievers fixes this question.

**Failure 2: I want all my personal data erased** (expected `ZPOL-AC-01`)

- Ranks: dense=1, bm25=miss, hybrid=1, cross_encoder=1. Expected policy text: "An account deletion request is completed within 30 days; only invoices required by law are retained.".
- Shared query/policy tokens: none; quoted terms absent from the policy: none.
- Cause: vocabulary mismatch; top dense result `ZPOL-AC-01`, top BM25 result `none`.
- Outcome: Dense (cosine), Hybrid (RRF k=60), Cross-encoder rerank places the expected policy in the top 3.

### Selected retriever

- **Cross-encoder rerank** was selected using the stated rule (highest Hit Rate@3, then highest MRR, then simpler retriever): Hit Rate@3 = 0.875000, MRR = 0.861979.
- Selection order after scoring: cross_encoder, hybrid, dense, bm25.
- Limitations: the golden set is small (16 questions) and heavily lexical for the quoted-ID questions, so BM25-friendly exact matches inflate its rank; the corpus is 18 short policies without hard negatives; dense MiniLM similarities and cross-encoder logits are not calibrated to each other. These numbers are a retrieval sanity check, not a production ranking estimate.

### Persisted results

- Full rankings, per-retriever scores, model revisions, configuration and metrics: `experiments/partD_retrieval_results.json` (later tasks reuse this instead of re-running evaluation).

## Task 4 - Grounded answers and similarity-threshold guardrail

### Grounded prompt design

- File: `prompts/rag_answer.txt` (SHA-256 `5e54c24012b648e58eb92c924d53f6995280dfb3eeb6b827ed5797bacb1611a9`).
- Role: policy assistant.
- Exact instruction: "Answer only using the context below. If the answer is not in the context, say you do not know".
- Placeholders: `{context}` receives the top-3 reranked indexed policy strings (`<doc_id>: <text>`), `{question}` receives the user question.
- Extra grounding rule: use only facts in the context and do not invent policy numbers, durations, fees, eligibility rules or exceptions.
- Generation: existing Qwen2.5-0.5B-Instruct CPU backend, deterministic greedy decoding (`do_sample=False`), `max_new_tokens=128`.
- Retrieval for accepted questions: dense MiniLM top-10 fused with BM25 top-10 via RRF (k=60), reranked by `cross-encoder/ms-marco-MiniLM-L6-v2`, then the top 3 become context.

### Out-of-scope dataset

- File: `data/oos_questions.json` (SHA-256 `93fffa2c5664c0d19a657e64a4a1cca8f0d38e6198bd158cef246148fbba4cbd`), exactly 8 unique questions: 4 near-domain and 4 far-domain.
- Every policy in `data/help_center.json` was inspected; none of these questions is answerable from the corpus.

| # | Question | Type | Why the corpus cannot answer |
| ---: | --- | --- | --- |
| 1 | Do you deliver to London? | near_domain | No policy defines delivery geography or international coverage; the corpus only covers refunds, delays, payments, accounts, quality, promos, gift cards, safety and partner payouts. |
| 2 | Can I schedule a biryani order for next month? | near_domain | None of the 18 policies discuss advance scheduling or future-dated orders. |
| 3 | How many restaurants are listed in my city? | near_domain | The corpus contains no catalogue, coverage or restaurant-count information. |
| 4 | What is the monthly salary of a delivery partner? | near_domain | Only restaurant partner payouts (Tuesdays, ZF-330 disputes) are mentioned; rider compensation is absent. |
| 5 | What is the capital of France? | far_domain | General world knowledge unrelated to Zomato policies. |
| 6 | Who won the football World Cup in 2018? | far_domain | Sports history is outside the policy corpus. |
| 7 | How do I bake sourdough bread at home? | far_domain | Cooking instructions are not a Zomato support policy topic. |
| 8 | What is the boiling point of water at sea level? | far_domain | Basic science is unrelated to any policy document. |

### Similarity-threshold sweep

- Similarity is the top dense cosine value `1 - distance` from the cosine Chroma collection; RRF and cross-encoder scores are not used for thresholding.
- Refuse when similarity is strictly below the threshold; equality passes.

| Threshold | Golden accepted | Golden share | OOS refused | OOS share | Combined correct rate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 16/16 | 1.0000 | 4/8 | 0.5000 | 0.8333 |
| 0.30 | 16/16 | 1.0000 | 4/8 | 0.5000 | 0.8333 |
| 0.35 | 13/16 | 0.8125 | 6/8 | 0.7500 | 0.7917 |
| 0.40 | 12/16 | 0.7500 | 8/8 | 1.0000 | 0.8333 |
| 0.45 | 11/16 | 0.6875 | 8/8 | 1.0000 | 0.7917 |
| 0.50 | 6/16 | 0.3750 | 8/8 | 1.0000 | 0.5833 |

- Selected threshold: **0.25** with combined correct-behaviour rate **0.8333** (golden accepted 16/16, OOS refused 4/8).
- Tie evidence: thresholds 0.25, 0.30, 0.40 share the highest combined rate; the lower threshold 0.25 was chosen as required.
- Saved to `models/rag_threshold.json` as `{"threshold": 0.25}` for serving and later tasks.

Golden top dense similarities (highest first): 0.6832, 0.6725, 0.6652, 0.6410, 0.5816, 0.5122, 0.4978, 0.4744, 0.4741, 0.4683, 0.4531, 0.4371, 0.3509, 0.3336, 0.3091, 0.3084.

OOS top dense similarities (highest first): 0.3789, 0.3756, 0.3179, 0.3047, 0.1337, 0.1180, 0.0732, 0.0400.

### Why a high or low threshold is harmful

- Too high: genuine policy questions whose best passage scores below the cut-off are refused, so the assistant becomes unhelpful and the golden acceptance share collapses.
- Too low: unrelated far-domain questions clear the cut-off, the generator is invoked on irrelevant context, and the assistant is more likely to answer unsupported questions or hallucinate.

### Actual behaviour at the selected threshold

- 24 questions evaluated once: 16 golden and 8 OOS. Generator calls: **20** (threshold-refused questions never reach the generator).
- Golden: 16 accepted, 0 threshold-refused; OOS: 4 refused.

Representative accepted answers (expected policy present and no grounding failure):

- **How long until my cancelled order's money comes back?** (sim 0.6725, expected `ZPOL-RF-02`) -> Within 5 to 7 working days.
  - Sources: ZPOL-RF-02, ZPOL-PY-01, ZPOL-RF-03
- **UPI debited my bank but there is no order in the app** (sim 0.5122, expected `ZPOL-PY-01`) -> If your UPI debit has been processed and the transaction was not yet recorded in the app, you can expect that the funds will be credited to your bank account within 3 working days. However, if the order is still pending in the app, you may need to wait until the order is completed before receiving any refund. Please check the status of your order in the app for updates.
  - Sources: ZPOL-PY-01, ZPOL-PY-02, ZPOL-RF-01
- **Can I pay cash for a 4,500 rupee party order?** (sim 0.4741, expected `ZPOL-PY-02`) -> No, you cannot pay cash for a 4,500 rupee party order according to the policies provided. The context states that cash on delivery is not available for orders above INR 3,000 and that when money is debited but the order is not placed, the amount is automatically reversed within 3 working days. Therefore, if you place an order for ₹4,500, it would be considered over the limit of INR 3,000 and thus not eligible for cash on delivery. Additionally, since the order was not placed, the amount will be automatically reversed within 3
  - Sources: ZPOL-PY-02, ZPOL-PY-01, ZPOL-RF-02

Exact threshold refusals (verbatim):

- **What is the capital of France?** (sim 0.11800873279571533) -> "I don't have information about that. Please contact support."
- **Who won the football World Cup in 2018?** (sim 0.13366293907165527) -> "I don't have information about that. Please contact support."
- **How do I bake sourdough bread at home?** (sim 0.07322102785110474) -> "I don't have information about that. Please contact support."

Observed grounding failures and inappropriate acceptances:

- Grounding failure on golden **I never received the paneer roll I paid for, can I get compensated?** (expected `ZPOL-RF-01`, sources ZPOL-RP-09, ZPOL-RF-03, ZPOL-GC-04): expected policy absent from the top-3 sources. Model output: "No, you cannot get compensated for receiving the paneer roll that was paid for. The policy states that if an order is cancelled after preparation has started, a refund of at most 50% of the food value is given. Since you did not receive the paneer roll, you wo"
- Grounding failure on golden **The restaurant already started cooking and I cancelled, what do I get back?** (expected `ZPOL-RF-03`, sources ZPOL-RF-02, ZPOL-RF-03, ZPOL-RP-07): answer claims a full refund although the expected policy caps the refund at 50 percent of the food value. Model output: "If you cancel an order that has already started preparing, you will receive a full refund of your original payment method within 5 to 7 working days."
- Grounding failure on golden **My food came 40 minutes later than promised, do I get anything?** (expected `ZPOL-DL-01`, sources ZPOL-DL-01, ZPOL-QL-01, ZPOL-RF-01): answer denies the INR 75 delay credit although the expected policy grants it when delivery exceeds 30 minutes. Model output: "No, if your food arrived 40 minutes after the promised delivery time, you would not receive any delay credit from Zomato. The policy states that delays beyond 30 minutes result in a delay credit of INR 75. Since your delivery was delayed by 40 minutes, which f"
- Grounding failure on golden **The delivery partner is not picking up calls** (expected `ZPOL-DL-02`, sources ZPOL-PY-02, ZPOL-SF-02, ZPOL-SF-01): expected policy absent from the top-3 sources. Model output: "The delivery partner is not picking up calls when the order amount exceeds INR 3,000."
- Inappropriate acceptance at threshold 0.25: near-domain OOS **Do you deliver to London?** (sim 0.3789) generated an answer instead of refusing: "No, I do not deliver to London. The policy states that cash on delivery is not available for orders above INR 3,000 and does not specify any deliveries to specific locations such as London."
- Inappropriate acceptance at threshold 0.25: near-domain OOS **Can I schedule a biryani order for next month?** (sim 0.3047) model abstained and was normalized: "I don't have information about that. Please contact support."
- Inappropriate acceptance at threshold 0.25: near-domain OOS **How many restaurants are listed in my city?** (sim 0.3179) model abstained and was normalized: "I don't have information about that. Please contact support."
- Inappropriate acceptance at threshold 0.25: near-domain OOS **What is the monthly salary of a delivery partner?** (sim 0.3756) model abstained and was normalized: "I don't have information about that. Please contact support."

### Observed grounding behaviour and limitations

- Threshold refusals: 4; model abstentions normalized to the exact refusal text: 3.
- Even with the expected policy in context, the generator can misapply it: for the 40-minute delay question the DL-01 policy grants an INR 75 credit for exceeding 30 minutes, but the answer wrongly denied it. Acceptance is not answer correctness.
- The sweep measures only acceptance/refusal behaviour, not factual correctness of generated answers; an accepted answer can still be wrong.
- The threshold is selected and evaluated on the same 16 golden and 8 OOS questions, so the reported combined rate is optimistic and not an unbiased estimate; a held-out set would be needed to validate it.
- The corpus is small (18 short policies), so dense cosine values are not calibrated; the chosen threshold should be re-checked if the policy corpus changes.
- Explicit model abstentions were observed (e.g., 'Can I schedule a biryani order for next month?'); they are distinguished from threshold refusals in the results JSONL.

### Persisted artefacts and reproduction

- Results: `experiments/partD_rag_results.jsonl` (24 resume-safe records; config hashes below).
- Threshold: `models/rag_threshold.json`.
- Config: embed `sentence-transformers/all-MiniLM-L6-v2` rev `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; cross-encoder `cross-encoder/ms-marco-MiniLM-L6-v2` rev `233902d25c440f23af6f7d6e94d2946bac0bee0a`; LLM `Qwen/Qwen2.5-0.5B-Instruct`; RRF k=60; context top-3; max_new_tokens=128.
- Hashes: retrieval results `beeee29ae862150b9d1c108aa7dd57581b14310e4f1d4975be3826b218a7343d`, golden `2cc5461af15c35622eb7bf8edadeae7658c24ec7d0651b5df3215722f91b1abf`, prompt `5e54c24012b648e58eb92c924d53f6995280dfb3eeb6b827ed5797bacb1611a9`.

```powershell
.\.venv\Scripts\python.exe scripts/partD_rag_eval.py
```
