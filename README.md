<p align="center">
  <img src="https://raw.githubusercontent.com/MazenMohamed20/MazenMohamed20/main/assets/33-repo-sentiment-imdb.png" alt="sentiment-imdb" width="100%">
</p>

# Sentiment Analysis on IMDB Reviews

Classify movie reviews as positive or negative with TF-IDF features and logistic regression.

A compact, classic NLP baseline. It trains on the 25,000 labelled training reviews of the IMDB dataset and evaluates on the 25,000 test reviews.

## How it works

```
review text -> TF-IDF (10,000 features, unigrams + bigrams) -> logistic regression -> positive / negative
```

`app.py` runs the whole pipeline in order:

1. Loads the IMDB dataset from Hugging Face `datasets`.
2. Fits a `TfidfVectorizer` (max 10,000 features, English stop words removed, 1-2 grams, `min_df=5`).
3. Trains `LogisticRegression` (`max_iter=1000`).
4. Prints accuracy and a classification report, and saves a confusion matrix plot.
5. Prints the 15 most positive and 15 most negative words by model coefficient.
6. Defines `predict_sentiment(text)`, which prints a label and confidence, and runs it on five sample sentences.

## Results

The repository's description reports about 90% test accuracy, from the author's run. The script prints the exact accuracy and per-class precision and recall when you run it, and nothing in the repository stores a result file, so the figure is not independently recorded here.

## Stack

Python, scikit-learn, Hugging Face `datasets`, matplotlib, NumPy.

## Repository layout

```
app.py              the full pipeline
requirements.txt    dependency names (with inline notes)
```

## Run it locally

```bash
git clone https://github.com/MazenMohamed20/Sentiment-Analysis-imdb.git
cd Sentiment-Analysis-imdb
pip install scikit-learn datasets matplotlib numpy
python app.py
```

The first run downloads the dataset. Training takes a couple of minutes on a laptop. Install the packages by name as shown: `requirements.txt` has explanatory arrows after each name, which `pip install -r` cannot parse.

## Limitations

- Bag-of-words baseline. It cannot handle sarcasm or mixed reviews well; the script's own test sentences include a mixed one for that reason.
- No saved model, no CLI, no web demo. It is a training script with a built-in prediction function.
- English reviews only.

## Author

Mazen Mohamed Fayez, [@MazenMohamed20](https://github.com/MazenMohamed20)


