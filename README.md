# Next Word Prediction using LSTM

## Project Overview
This project implements a Next Word Prediction system using Long Short-Term Memory (LSTM), a type of Recurrent Neural Network (RNN).

The model is trained on the text of *The Blue Castle* and predicts the next word based on the previous two words provided by the user.

## Technologies Used
- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Natural Language Processing (NLP)
- Deep Learning (LSTM)

## Project Files

- `next_word_LSTM.py` – Python code for text preprocessing, tokenization, model training, and next-word prediction.
- `blue_castle.txt` – Text dataset used for training.

## Model Architecture
1. Embedding Layer
2. LSTM Layer
3. LSTM Layer
4. Dense Layer (ReLU activation)
5. Output Layer (Softmax activation)

## Project Workflow
1. Loading the text dataset.
2. Text cleaning and preprocessing.
3. Tokenization and vocabulary creation.
4. Converting words into numerical sequences.
5. Preparing input and target data.
6. One-hot encoding.
7. Building and training the LSTM model.
8. Saving the trained model using ModelCheckpoint.
9. Predicting the next word from user input.

## How to Run

**1. Clone the repository**

```bash
git clone https://github.com/Kirtisharma2231/Next-Word-Prediction-LSTM.git
```

**2. Open the project folder**

```bash
cd Next-Word-Prediction-LSTM
```

**3. Install dependencies**

```bash
pip install tensorflow numpy pandas
```

**4. Run the Python file**

```bash
python next_word_LSTM.py
```

Enter a sentence to get the predicted next word. Enter `0` to exit.

## Dataset
The project uses the text of *The Blue Castle* by L. M. Montgomery.

Text source: Project Gutenberg.

## Learning Objectives
- Understanding text preprocessing and tokenization.
- Learning how word embeddings work.
- Understanding LSTM architecture.
- Implementing sequence-based text prediction.
- Building a basic NLP application using Deep Learning.
