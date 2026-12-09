# Real-Time Customer Satisfaction Predictor

A machine learning-powered web application that analyzes e-commerce customer reviews and predicts customer satisfaction through sentiment classification and interactive analytics.

The application extracts product reviews, processes textual data, and classifies customer opinions into three sentiment categories: **Positive, Neutral, and Negative**.

The application combines a Naive Bayes classifier with a custom lexicon-based sentiment scoring mechanism to provide more context-aware predictions.

## Overview

Understanding customer feedback is essential for evaluating product quality and customer satisfaction. However, manually analyzing thousands of reviews is time-consuming and inefficient.

It addresses this problem by automating the review analysis process using Natural Language Processing (NLP) and Machine Learning.

The application uses a multi-strategy web scraping pipeline to collect e-commerce reviews, applies a weighted ensemble model for sentiment classification, and presents the results through an interactive analytics dashboard.

## Key Features

- **Automated Review Extraction:** Collects e-commerce product reviews using a multi-strategy BeautifulSoup scraping pipeline.
- **Three-Class Sentiment Classification:** Categorizes reviews into Positive, Neutral, and Negative sentiments.
- **Weighted Ensemble Model:** Combines a Naive Bayes classifier with a custom lexicon-based sentiment scorer.
- **Context-Aware Sentiment Analysis:** Implements a recency-bias mechanism to handle contrastive clauses such as "but" and "however".
- **Sentiment Analytics Dashboard:** Generates visual insights into customer feedback using Matplotlib.
- **Real-Time Analysis:** Processes extracted reviews and presents sentiment analytics through a Flask web application.

## Machine Learning Approach

The project uses a weighted ensemble approach combining two complementary sentiment analysis techniques.

### 1. Naive Bayes Classifier

A machine learning-based classifier built using Scikit-learn to identify sentiment patterns from labeled review data.

### 2. Custom Lexicon-Based Scorer

A rule-based sentiment scoring mechanism that evaluates sentiment-bearing words and phrases to complement the machine learning model.

### 3. Weighted Ensemble

The predictions from both approaches are combined to produce the final sentiment classification.

### 4. Recency-Bias Mechanism

A custom 80/20 weighting mechanism is implemented to handle contrastive clauses.

For example:

"This product is good, but the battery life is terrible."

In such sentences, the sentiment expressed after contrastive terms such as "but" or "however" receives greater importance.

This helps improve classification in cases involving:
- Contrastive statements.
- Negation.
- Intensifiers.
- Failure-related keywords.

## Model Performance

| Metric | Result |
|---|---:|
| Classification Accuracy | ~86% |
| Labeled Reviews | 23,000 |
| Sentiment Categories | 3 |
| Ensemble Components | 2 |

*Accuracy is the reported project result, not a guarantee of performance on every dataset.*

## Analytics Dashboard

The application generates visual analytics to help understand customer satisfaction patterns.

Dashboard visualizations include:

- **Rating Distribution:** Distribution of customer ratings.
- **Recommendation Split:** Breakdown of recommendation-related feedback.
- **Category Breakdown:** Sentiment and review distribution across categories.
- **Department Averages:** Aggregated analytical insights across departments.

Visualizations are generated using Matplotlib and dynamically embedded into Flask-rendered Jinja2 templates using Base64 encoding.

## Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Backend Framework | Flask |
| Machine Learning | Scikit-learn |
| NLP | Natural Language Processing |
| Sentiment Analysis | Naive Bayes, Custom Lexicon-Based Scoring |
| Web Scraping | BeautifulSoup |
| Data Visualization | Matplotlib |
| Frontend Rendering | HTML, Jinja2 |

## Application Workflow

1. **Review Extraction:** Collect product reviews from e-commerce platforms using BeautifulSoup.
2. **Text Processing:** Prepare extracted review text for sentiment analysis.
3. **Sentiment Prediction:** Apply the Naive Bayes classifier and custom lexicon-based scoring mechanism.
4. **Ensemble Classification:** Combine the predictions using the weighted ensemble approach.
5. **Context Adjustment:** Apply recency bias to account for contrastive clauses and improve edge-case classification.
6. **Analytics Generation:** Aggregate predictions and generate visualizations using Matplotlib.
7. **Dashboard Presentation:** Render the resulting analytics dynamically through Flask and Jinja2.



## Getting Started

### Prerequisites

- Python 3.x
- pip
- Git

### Installation

1. Clone the repository:

```bash
git clone https://github.com/Santha16ram/Real-Time-Customer-Satisfaction-Prediction

2. Navigate into the project directory:

```bash
cd Real-Time-Customer-Satisfaction-Prediction
```

3. Create a virtual environment:

```bash
python -m venv venv
```

4. Activate the virtual environment.

**Linux / macOS:**

```bash
source venv/bin/activate
```

**Windows:**

```bash
venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Start the Flask application:

```bash
python app.py
```

7. Open the application in your browser at:

```text
http://127.0.0.1:5000
```

*Ensure the repository contains the corresponding entry point, dependency file, and required model/data assets before using these commands.*

## Future Improvements

Potential extensions include:

- Expanding support for additional e-commerce platforms.
- Improving sentiment classification for complex linguistic expressions.
- Adding multilingual review analysis.
- Introducing product-level sentiment comparisons.
- Tracking changes in customer satisfaction over time.
- Improving model evaluation with additional performance metrics.

## Project Highlights

- Developed a Flask-based customer satisfaction prediction application.
- Implemented a multi-strategy review scraping pipeline.
- Built a weighted ensemble combining Naive Bayes and custom lexicon-based sentiment scoring.
- Achieved approximately 86% classification accuracy on 23,000 labeled reviews.
- Designed an 80/20 recency-bias mechanism for handling contrastive clauses.
- Developed dynamic analytics dashboards using Matplotlib and Jinja2.

