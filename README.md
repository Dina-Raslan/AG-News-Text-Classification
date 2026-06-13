# AG News Text Classification

A complete NLP pipeline for classifying news articles into 4 categories:
**World**, **Sports**, **Business**, and **Sci/Tech**.

## Live Demo
Try the app here: [AG News Classifier on Hugging Face Spaces](https://huggingface.co/spaces/Dina-Raslan/AG-News-Classifier)

## Dataset
- **AG News Corpus** — 120,000 news articles, perfectly balanced (30,000 per class)
- Train: 96,000 articles | Test: 24,000 articles

## Results

| Model | Accuracy | F1 (macro) |
|---|---|---|
| SVM + TF-IDF | 91.12% | 0.91 |
| CNN (Keras) | 90.98% | 0.91 |

## Pipeline

### 1. Preprocessing
- Lowercase, remove punctuation and numbers
- Remove stopwords using NLTK
- TF-IDF vectorization (10,000 features, unigrams + bigrams)

### 2. SVM Classifier
- LinearSVC trained on 96,000 articles
- Fast, interpretable, and production-ready

### 3. CNN Classifier
- Architecture: Embedding → Conv1D → GlobalMaxPooling → Dense → Dropout
- Early stopping applied to prevent overfitting

### 4. Feature Importance Analysis
Extracted SVM coefficients per class to identify the most predictive 
words per category. Key finding: Sports is highly separable due to 
unique vocabulary, while Business and Sci/Tech share significant overlap.

### 5. Error Analysis
Analyzed all 2,132 misclassifications:

| Error Type | Count |
|---|---|
| Business → Sci/Tech | 451 |
| Sci/Tech → Business | 446 |

These represent genuinely ambiguous cases even for human readers.

## Key Findings
1. A well-tuned SVM matches a CNN on this dataset — deep learning is not always better
2. Both models achieve identical F1 (0.91), confirming classical ML can match deep learning on well-structured text data
3. Business and Sci/Tech are the hardest pair to separate due to vocabulary overlap
4. Sports is the easiest class — almost no confusion with other categories
5. Early stopping is essential — without it the CNN overfits after epoch 2

## Stack
Python, Scikit-learn, TensorFlow/Keras, NLTK, Pandas, NumPy, Matplotlib, Seaborn, Gradio, Hugging Face Spaces

