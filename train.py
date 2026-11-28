"""Retrain vectorizer.pkl and model.pkl with the locally installed scikit-learn."""
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score

# importing app would launch streamlit UI, so copy the preprocessing here
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

ps = PorterStemmer()
stop = set(stopwords.words('english'))


def transform_text(text):
    tokens = nltk.word_tokenize(text.lower())
    tokens = [t for t in tokens if t.isalnum()]
    tokens = [t for t in tokens if t not in stop and t not in string.punctuation]
    return " ".join(ps.stem(t) for t in tokens)


df = pd.read_csv('spam.csv', encoding='latin1')[['v1', 'v2']]
df.columns = ['target', 'text']
df = df.drop_duplicates(keep='first')
df['target'] = (df['target'] == 'spam').astype(int)
df['transformed'] = df['text'].apply(transform_text)

tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(df['transformed']).toarray()
y = df['target'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)
mnb = MultinomialNB()
mnb.fit(X_train, y_train)
pred = mnb.predict(X_test)
print("accuracy", accuracy_score(y_test, pred), "precision", precision_score(y_test, pred))

# final model on all data
mnb.fit(X, y)
pickle.dump(tfidf, open('vectorizer.pkl', 'wb'))
pickle.dump(mnb, open('model.pkl', 'wb'))
print("saved")
