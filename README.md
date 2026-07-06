# Star Wars Semantic Guesser

A Contexto-style semantic word-guessing game built in Google Colab, powered by a custom CBOW embeddings model trained from scratch in TensorFlow on the original Star Wars trilogy scripts.

## How it works

- The three original trilogy scripts are loaded and preprocessed (stop-word removal, lemmatization, script-direction/name cleanup, frequency filtering) into a single training corpus.
- A CBOW model is trained in TensorFlow to learn word embeddings from that corpus, using a dropout layer on the embedding output to prevent the model from relying on any single dimension and to encourage more generalizable representations.
- A second embeddings model is trained with Word2Vec on the same corpus as a benchmark for the custom CBOW model.
- Each turn, the player guesses a word, and the game ranks that guess using cosine similarity with the secret word. Guesses and ranks are logged to a running feedback dataframe, with each guess and rank sorted and printed each turn.

## Files

- `star_wars_contexto.ipynb` — the full Colab notebook: preprocessing, CBOW model training, Word2Vec benchmark, and the guessing game loop.
- `StarWars_EpisodeIV_script.txt`, `StarWars_EpisodeV_script.txt`, `StarWars_EpisodeVI_script.txt` — the original trilogy scripts used as the training corpus.

## Tech

Python, TensorFlow, Gensim/Word2Vec, scikit-learn, pandas, NLTK, Google Colab.

## Results and limitations

The custom CBOW model successfully learns embeddings from the corpus, but rankings are only consistently meaningful for words that are well-represented in the scripts. Because the corpus is limited to three movie scripts, many guesses aren't related closely enough to the secret word to produce a useful signal. The clearest next steps are expanding the corpus and more aggressive stop-word/noise cleaning to sharpen the rankings.
