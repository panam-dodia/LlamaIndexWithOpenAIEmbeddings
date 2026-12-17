# LlamaIndex with OpenAI Embeddings

A Retrieval Augmented Generation (RAG) pipeline that answers questions about research papers in PDF form, built with [LlamaIndex](https://www.llamaindex.ai/) and OpenAI. Answers are shown with the source passages they came from.

## How it works

1. **Load:** read the PDFs in `data/` with `SimpleDirectoryReader`.
2. **Index:** split them into chunks, embed the chunks with OpenAI, and store them in an in-memory `VectorStoreIndex`.
3. **Retrieve:** fetch the 4 chunks most similar to the question.
4. **Filter:** drop chunks with a similarity score below 0.75.
5. **Answer:** generate a response from the remaining chunks and print it with its sources.

## Setup

You need Python and an [OpenAI API key](https://platform.openai.com/api-keys). Running the notebook makes paid API calls.

```bash
git clone https://github.com/panam-dodia/LlamaIndexWithOpenAIEmbeddings.git
cd LlamaIndexWithOpenAIEmbeddings
python -m venv venv
```

Activate the environment:

```bash
venv\Scripts\activate         # Windows
source venv/bin/activate      # macOS / Linux
```

Install the dependencies:

```bash
pip install -r requirements.txt ipykernel
```

Create a `.env` file in the project folder:

```
OPENAI_API_KEY=your-key-here
```

## Add the papers

The PDFs are not included in this repository. Create a `data/` folder and put your own PDFs in it, or download the two papers used in the notebook:

- [CoSeR: Bridging Image and Language for Cognitive Super-Resolution](https://arxiv.org/abs/2311.16512)
- [SeeSR: Towards Semantics-Aware Real-World Image Super-Resolution](https://arxiv.org/abs/2311.16518)

## Usage

Open `test.ipynb` in VS Code or Jupyter, select the `venv` kernel, and run the cells in order. To ask your own question, change the query:

```python
response = query_engine.query("What is SeeSR")
pprint_response(response, show_source=True)
```

Example answer (shortened):

> SeeSR is a Real-ISR method that utilizes semantic prompts to enhance the generative capability of pre-trained T2I diffusion models.

## Settings

Both values are set in the notebook:

| Setting | Value | Effect |
| --- | --- | --- |
| `similarity_top_k` | `4` | Number of chunks retrieved per question |
| `similarity_cutoff` | `0.75` | Minimum similarity score for a chunk to be used |

If you get an empty response, no chunk passed the cutoff. Try lowering `similarity_cutoff`.
