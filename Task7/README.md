# Task 7 – Fine-Tuning a Cross-Encoder Reranker

## 1. Objective

The objective of Task 7 is to build and fine-tune a cross-encoder reranking model for retrieving relevant information from GeM (Government e-Marketplace) tender documents.

The system takes a user question and candidate tender text chunks as input. The cross-encoder jointly processes each question–chunk pair and produces a relevance score. Candidate chunks are ranked according to these scores.

The experiment compares:

1. Zero-shot performance of the pretrained cross-encoder.
2. Performance of the fine-tuned cross-encoder.

## 2. Dataset

The dataset contains 10 GeM tender PDFs:

- Gem1.pdf to Gem10.pdf.
- 30 questions in total, with 3 questions per tender.
- Each question has an expected answer.

### Train/Test Split

| Split | Tenders | Questions |
|---|---|---:|
| Training | Gem1–Gem7 | 21 |
| Testing | Gem8–Gem10 | 9 |
| Total | Gem1–Gem10 | 30 |

Tender-level splitting evaluates the model on tenders that were not used for fine-tuning.

## 3. Token-Based Chunking

The tender documents are divided into chunks using the tokenizer of the pretrained cross-encoder.

**Base model:** `cross-encoder/ms-marco-MiniLM-L-6-v2`

### Chunking Configuration

| Parameter | Value |
|---|---:|
| Chunk size | 350 tokens |
| Overlap | 50 tokens |
| Step size | 300 tokens |
| Total chunks | 226 |
| Maximum chunk length | 350 tokens |
| Average chunk length | 340.01 tokens |
| Minimum chunk length | 51 tokens |
| Chunks exceeding 350 tokens | 0 |
| Chunks exceeding 512 tokens | 0 |

The tokenizer converts the extracted text into token IDs. Chunks are created using these token IDs and then decoded back into text.

The overlap preserves context between consecutive chunks and helps reduce the chance of losing relevant information at chunk boundaries.

### Combined Input Validation

The question and candidate chunk are passed together to the cross-encoder. Therefore, both must fit within the model's maximum sequence length.

All 394 training pairs were validated using the model tokenizer, including special tokens and without truncation.

| Measurement | Result |
|---|---:|
| Training pairs | 394 |
| Shortest combined input | 175 tokens |
| Longest combined input | 396 tokens |
| Average combined input | 374.28 tokens |
| Inputs exceeding 512 tokens | 0 |

All validated training pairs fit within the model's 512-token input limit.

## 4. Multi-Positive Relevance Mapping

A question may be answered using information present in more than one chunk. Therefore, the experiment uses multi-positive relevance mapping.

The file `data/positive_chunk_mapping.csv` stores the relevant chunk IDs for each question.

A question can have multiple positive chunks when the required information is present across different chunks.

### Mapping Validation

- All 30 questions have positive mappings.
- There are 52 positive chunk assignments in total.
- 33 positive assignments belong to the training split.
- 19 positive assignments belong to the test split.
- All mapped chunk IDs exist.
- All mapped chunks belong to the same tender as their corresponding questions.

This approach allows the evaluation to consider multiple relevant chunks instead of only one designated positive chunk.

## 5. Hard-Negative Mining and Training Data

Hard negatives are candidate chunks from the same tender that are not included in the positive mapping.

These examples are useful because they may contain related tender information but do not directly support the specific question.

The hard-negative mining process:

1. Loads the revised chunks and positive mappings.
2. Considers candidate chunks from the corresponding tender.
3. Excludes all mapped positive chunks.
4. Selects hard-negative candidates.
5. Saves the resulting negative pairs.

### Training Dataset

| Pair Type | Count |
|---|---:|
| Positive pairs | 33 |
| Negative pairs | 361 |
| Total training pairs | 394 |

The final training dataset contains 394 question–chunk pairs.

## 6. Fine-Tuning Configuration

The cross-encoder was fine-tuned using the following configuration:

| Parameter | Value |
|---|---|
| Base model | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Training data | data/train_pairs.jsonl |
| Epochs | 3 |
| Batch size | 8 |
| Learning rate | 2e-5 |
| Maximum sequence length | 512 |
| Device | CPU |
| Training steps | 150 |
| Training loss | 0.1693 |
| Training runtime | Approximately 20.8 seconds |

The fine-tuned model was saved at:

`models/fine_tuned_reranker_token350/`

## 7. Evaluation Methodology

The evaluation compares:

1. **Zero-shot:** The pretrained cross-encoder without fine-tuning.
2. **Fine-tuned:** The cross-encoder trained using the revised dataset.

The evaluation uses 9 test questions from Gem8, Gem9, and Gem10.

For each question, candidate chunks are restricted to the corresponding tender. The model scores the question–chunk pairs and ranks the candidate chunks.

Three evaluation metrics are used:

### Recall@5

Measures the fraction of relevant chunks retrieved among the top five results.

For each question:

`Relevant chunks in top 5 / Total relevant chunks`

### MRR@10

Mean Reciprocal Rank measures how highly the first relevant chunk appears within the top ten results.

A higher score indicates that the first relevant result tends to appear closer to the top.

### NDCG@10

Normalized Discounted Cumulative Gain evaluates ranking quality while considering the positions of multiple relevant chunks.

A higher score indicates that relevant chunks are ranked closer to the top.

## 8. Final Evaluation Results

| Model | Recall@5 | MRR@10 | NDCG@10 |
|---|---:|---:|---:|
| Zero-shot | 0.8519 | 0.8889 | 0.8836 |
| Fine-tuned | **0.9352** | **0.9444** | **0.9414** |

### Observations

1. The fine-tuned model outperforms the zero-shot model across all three evaluation metrics.
2. Recall@5 improves from 0.8519 to 0.9352.
3. MRR@10 improves from 0.8889 to 0.9444.
4. NDCG@10 improves from 0.8836 to 0.9414.
5. The results indicate that fine-tuning improves the model's ability to rank relevant tender chunks higher.

The evaluation contains only 9 test questions, so these results should not be treated as proof of generalization across all tender documents.

## 9. Project Structure

```text
Task7/
│
├── Tenders/
│   └── GeM/
│       ├── Gem1.pdf
│       ├── Gem2.pdf
│       ├── ...
│       └── Gem10.pdf
│
├── data/
│   ├── pages_text.jsonl
│   ├── chunks.jsonl
│   ├── questions.csv
│   ├── positive_chunk_mapping.csv
│   ├── hard_negatives.jsonl
│   └── train_pairs.jsonl
│
├── models/
│   └── fine_tuned_reranker_token350/
│
├── results/
│   ├── zero_shot_results.json
│   ├── original_fine_tuned_results.json
│   ├── token350_fine_tuned_results.json
│   └── model_comparison_token350.json
│
└── scripts/
    ├── extract_text.py
    ├── chunk_tenders.py
    ├── inspect_chunks.py
    ├── validate_questions.py
    ├── map_positive_chunks.py
    ├── mine_hard_negatives.py
    ├── prepare_training_data.py
    ├── train_reranker.py
    └── evaluate_reranker.py
```

## 10. Execution Workflow

Run the scripts from the project root using PowerShell:

```powershell
python .\Task7\scripts\extract_text.py
python .\Task7\scripts\chunk_tenders.py
python .\Task7\scripts\inspect_chunks.py
python .\Task7\scripts\validate_questions.py
python .\Task7\scripts\map_positive_chunks.py
python .\Task7\scripts\mine_hard_negatives.py
python .\Task7\scripts\prepare_training_data.py
python .\Task7\scripts\train_reranker.py
python .\Task7\scripts\evaluate_reranker.py
```

The training and evaluation stages depend on the preceding data preparation steps.

## 11. Limitations

- The dataset contains only 10 tender documents.
- The test split contains only 9 questions.
- Candidate chunks are restricted to the corresponding tender rather than searching across the entire collection.
- Performance on unseen tenders outside this dataset has not yet been established.

## 12. Conclusion

Task 7 implements a cross-encoder reranking system for retrieving relevant information from GeM tender documents.

Tokenizer-based chunking was used with a 350-token limit and 50-token overlap. Multi-positive relevance mapping and hard-negative mining were incorporated to create the training dataset.

The fine-tuned model achieved Recall@5 of 0.9352, MRR@10 of 0.9444, and NDCG@10 of 0.9414, outperforming the zero-shot model across all three metrics.

The experiment demonstrates how tokenizer-aware chunking and fine-tuning can improve the retrieval and ranking of relevant tender information.  