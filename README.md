# 🧠 NLP Sentiment Analysis & Text Intelligence Engine
> Advanced Multi-Model NLP Pipeline | Natural Language Processing

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![NLTK](https://img.shields.io/badge/NLTK-3.7+-green)
![ScikitLearn](https://img.shields.io/badge/ScikitLearn-1.0+-orange)
![Status](https://img.shields.io/badge/Status-Completed-green)

## 📌 Problem Statement
Customer reviews contain valuable sentiment signals that businesses need to
understand at scale. This project builds an advanced NLP pipeline to classify
product reviews into positive, negative, and neutral sentiment with
aspect-level granularity.

## 🎯 Key Features
- 3000 realistic product reviews across 8 categories
- Advanced NLP preprocessing pipeline (clean → tokenise → lemmatise)
- Feature engineering: TF-IDF Unigrams + Bigrams + Trigrams + Custom Lexicon
- 6 ML models trained and compared
- LDA Topic Modelling — 5 hidden topics discovered
- Aspect-Based Sentiment Analysis (ABSA) — 8 product aspects
- Hyperparameter tuning with GridSearchCV
- Production-ready text intelligence API

## 🤖 Models Compared
| Model | Accuracy | F1 Score |
|-------|----------|----------|
| **Logistic Regression** | **~88%** | **~87%** |
| Linear SVM | ~87% | ~86% |
| Complement Naive Bayes | ~85% | ~84% |
| SGD Classifier | ~85% | ~84% |
| Random Forest | ~82% | ~81% |
| Gradient Boosting | ~80% | ~79% |

## 🛠️ Tech Stack
- **Language:** Python 3.8+
- **NLP:** NLTK, TF-IDF, N-Grams, Sentiment Lexicons
- **ML:** Scikit-Learn, Logistic Regression, SVM, Naive Bayes
- **Topic Modelling:** LDA (Latent Dirichlet Allocation)

## 📊 Key Insights
1. Combined features (TF-IDF + N-Grams + Custom) beat single TF-IDF by ~4%
2. Bigrams capture negations like "not good" — critical for accuracy
3. LDA discovered 5 topics: Quality, Experience, Delivery, Technical, Value
4. ABSA reveals fine-grained insights per product aspect
5. Logistic Regression outperforms Random Forest on sparse text data

## 🔬 Discovered Topics (LDA)
| Topic | Key Words |
|-------|-----------|
| Product Quality | build, material, durable, quality, sturdy |
| Customer Experience | service, support, helpful, response, team |
| Delivery & Packaging | delivery, package, shipping, arrived, box |
| Technical Performance | performance, speed, battery, fast, smooth |
| Value for Money | price, value, worth, cost, expensive |

## 🚀 How to Run
```bash
git clone https://github.com/SARAYU39/nlp-sentiment-analysis-engine
cd nlp-sentiment-analysis-engine
pip install pandas numpy scikit-learn matplotlib seaborn nltk
jupyter notebook NLP_Sentiment_Analysis_Engine.ipynb
```

## 📁 Project Structure
