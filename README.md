# Text2Tensor Lab

Text2Tensor Lab is a Streamlit learning app scaffold for visualizing Chapter 2 concepts from *Build a Large Language Model From Scratch*.

The eventual flow is:

```text
raw text -> tokens -> token IDs -> special tokens -> sliding-window input/target pairs -> token embeddings -> positional embeddings -> final LLM input tensors
```

## Current Status

This project is scaffold only. It includes a runnable Streamlit shell, placeholder pages, clean module boundaries, TODO comments, and lightweight tests. The real tokenizer, sliding-window, embedding, and visualization logic is intentionally left for you to implement.

## Run The App

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Run Tests

```bash
pytest
```

## Intended Learning Path

1. Start with `src/tokenizer/simple_tokenizer.py` and replace the whitespace-only placeholder with a real tokenizer.
2. Explore vocabulary behavior in `src/ui/pages/vocabulary_page.py`.
3. Implement input/target generation in `src/pipeline/sliding_window.py`.
4. Add token embedding lookup in `src/pipeline/embeddings.py`.
5. Add positional embeddings and combine them with token embeddings.
6. Connect the complete journey in `src/pipeline/text_pipeline.py`.

## Module Overview

- `app.py`: Streamlit entry point and page router.
- `src/config.py`: Shared app defaults and constants.
- `src/sample_texts.py`: Small sample texts for experimenting.
- `src/tokenizer/`: Tokenizer interface and placeholder tokenizer classes.
- `src/pipeline/`: Future text-to-tensor pipeline steps.
- `src/ui/pages/`: One placeholder page per Chapter 2 concept.
- `src/ui/components/`: Small reusable Streamlit display components.
- `src/utils/`: Formatting and validation helpers.
- `tests/`: Interface and placeholder behavior tests.

## Future Milestones

- Add GPT-style tokenization with `tiktoken`.
- Visualize tokens, token IDs, and vocabulary lookup.
- Generate sliding-window input/target pairs.
- Implement PyTorch token embedding lookup.
- Implement positional embeddings.
- Add tensor shape diagrams and richer visualizations.
- Build a full pipeline view that connects every stage.
