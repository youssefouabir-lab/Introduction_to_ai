# Character-Level LSTM Text Generator (Alice in Wonderland)

A character-level language model built with TensorFlow/Keras to generate text in the style of Lewis Carroll’s *Alice's Adventures in Wonderland*.

This project downloads raw text directly from Project Gutenberg, preprocesses and tokenizes the text at the character level, trains an LSTM neural network on sliding sequence windows, and includes a temperature-scaled text generation function.

**Project Overview**

* **Dataset Source:** *Alice's Adventures in Wonderland* by Lewis Carroll (Project Gutenberg)
* **Model Architecture:** Embedding Layer $\rightarrow$ Single-layer LSTM $\rightarrow$ Dense Output (Softmax)
* **Input Representation:** Sequence length of 60 characters predicting the 61st character ($V = 51$ unique characters)
* **Framework:** TensorFlow / Keras, NumPy, Matplotlib, Requests

**Model Architecture**

The neural network is built sequentially using TensorFlow/Keras:

```python
model = models.Sequential([
    layers.Embedding(input_dim=V, output_dim=64),
    layers.LSTM(256),
    layers.Dense(V, activation="softmax")
])

**Training & Performance**
The model was trained using sparse_categorical_crossentropy loss and the adam optimizer across 15 epochs.

Batch Size: 256

Validation Split: 10%
