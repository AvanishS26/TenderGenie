# Task 6 - Zero-Shot Vision-Language Model on Tender Pages

## 1. Objective

The objective of this task was to evaluate a small open-source Vision-Language Model (VLM) on 20 selected tender document pages.

The model was evaluated for two tasks:

1. Markdown extraction: Convert tender page images into Markdown text.
2. Question answering: Answer questions based on the information present in tender page images.

## 2. Model Used

- Model: HuggingFaceTB/SmolVLM-500M-Instruct
- Model type: Vision-Language Model
- Model size: Approximately 500 million parameters
- Framework: Hugging Face Transformers
- Deep learning framework: PyTorch
- Device: NVIDIA GPU (CUDA)

The model was selected because it is relatively lightweight and satisfies the requirement of using a VLM with no more than 2 billion parameters.

## 3. Dataset

A total of 20 tender page images were selected from the CPPP and GeM practice datasets.

- CPPP pages: 10
- GeM pages: 10
- Total pages: 20

The selected images are stored in the `selected_pages` directory.

## 4. Experiments Performed

### 4.1 Markdown Extraction

The VLM was provided with each tender page image and instructed to extract its contents in Markdown format.

The generated Markdown files are stored in:

`outputs/markdown/`

### 4.2 Question Answering

The VLM was also evaluated on question answering. It received a tender page image along with a question and generated an answer based on the visual information.

The generated answers are stored in:

`outputs/questions/`

## 5. Performance Results

The following measurements were collected across the 20 selected pages.

| Metric | Markdown Extraction | Question Answering |
|---|---:|---:|
| Pages processed | 20 | 20 |
| Average time per page | 25.57 seconds | 11.36 seconds |
| Total processing time | 511.42 seconds | 227.15 seconds |
| Maximum measured GPU memory | 1.44 GB | 1.44 GB |

### Measurement Methodology

- Processing time was measured using Python's `time.perf_counter()`.
- CUDA synchronization was performed before and after generation to ensure GPU operations were completed before measuring.
- Peak GPU memory allocation was measured using `torch.cuda.max_memory_allocated()`.
- Peak memory statistics were reset before each page was processed.
- The measured processing time includes image preprocessing and model generation.
- GPU memory values represent peak memory allocated by PyTorch during the measured operation.

The measurements are recorded in `outputs/performance.csv`.

## 6. Observed Failures

1. **Incomplete Text Extraction (Gem5.pdf, Page 6):** Despite the page containing substantial readable tender information, the VLM extracted only `6 / 7`, completely missing the remaining document content.

2. **Repetitive Text Generation (CPPP3.pdf, Page 3):** The VLM repeatedly generated the phrase `Letter of Acceptance` approximately 100 times instead of extracting the page content accurately, resulting in repetitive and unusable Markdown output.

3. **Repetitive Text Generation and Poor Layout Understanding (CPPP4.pdf, Page 3):** The VLM repeatedly generated the heading `Tender Inviting Authority` instead of properly extracting the document's content and structure, resulting in incomplete and redundant output.

## 7. Observations and Limitations

- The VLM was able to process tender page images and generate both Markdown text and question-answering outputs.
- Question answering was faster on average than Markdown extraction.
- The model sometimes failed to extract dense document content completely.
- Repetitive generation affected the quality and usability of some Markdown outputs.
- The model occasionally struggled to understand the structure and layout of tender documents.
- These results show that a lightweight zero-shot VLM can perform basic document understanding, but its outputs require validation before being used for reliable tender information extraction.

## 8. Check Yourself

**Question:** Encoder-only vs decoder-only: which one is a reranker usually built on?

**Answer:** A reranker is usually built on an encoder-only architecture, such as BERT.

An encoder-only model processes the query and candidate document together and produces a relevance score indicating how well the document matches the query.

Decoder-only models, on the other hand, are primarily designed for autoregressive text generation.
