"""Example: Compare chunking strategies on the same document.

Usage:
    python -m examples.chunking_comparison
"""

from src.chunker import FixedSizeChunker, RecursiveChunker, SemanticChunker
from src.document_loader import Document

SAMPLE_TEXT = """# Introduction to Neural Networks

Neural networks are computing systems inspired by biological neural networks. They consist of
interconnected nodes organized in layers. The input layer receives data, hidden layers process
it, and the output layer produces results.

## Types of Neural Networks

### Feedforward Networks
The simplest type where information flows in one direction. Used for classification and regression.

### Convolutional Neural Networks (CNNs)
Specialized for processing grid-like data such as images. They use convolutional layers to detect
features like edges, textures, and patterns.

### Recurrent Neural Networks (RNNs)
Designed for sequential data. They maintain hidden state that captures information from previous
time steps. LSTMs and GRUs are improved variants that handle long-range dependencies.

## Training

Training involves forward propagation, loss calculation, and backpropagation. Gradient descent
optimizes the network's weights to minimize the loss function. Learning rate, batch size, and
number of epochs are key hyperparameters.

## Applications

Neural networks power many modern AI applications: image recognition, natural language processing,
speech synthesis, game playing, and autonomous vehicles."""


def main() -> None:
    doc = Document(content=SAMPLE_TEXT, metadata={"source": "neural_networks.md"})

    strategies = [
        ("Fixed (256 chars)", FixedSizeChunker(chunk_size=256, overlap=30)),
        ("Recursive (256 chars)", RecursiveChunker(chunk_size=256, overlap=30)),
        ("Semantic (256 chars)", SemanticChunker(chunk_size=256)),
    ]

    for name, chunker in strategies:
        chunks = chunker.chunk(doc)
        print(f"\n{'='*60}")
        print(f"Strategy: {name} — {len(chunks)} chunks")
        print(f"{'='*60}")
        for i, chunk in enumerate(chunks):
            print(f"\n  Chunk {i} ({len(chunk.content)} chars):")
            print(f"  {chunk.content[:120]}...")


if __name__ == "__main__":
    main()
