import streamlit as st

import pickle
tfidf=pickle.load(open('vectorizer.pkl','rb'))
model=pickle.load(open('model.pkl','rb'))

st.title('Email-Spam-Classifier')

input_sms=st.text_area('Enter the message')

# 1.Preprocess

import nltk

from nltk.stem.porter import PorterStemmer
ps=PorterStemmer() # Stemming

import string # punctuations

from nltk.corpus import stopwords # to remove the stop words
def transform_text(text):
    text=text.lower()
    text=nltk.word_tokenize(text)

    y=[]
    for i in text:
        if(i.isalnum()):
            y.append(i)
    text=y[:] # creates a copy of it
    y.clear()

    for i in text:
        if i not in string.punctuation and i not in stopwords.words('english'):
            y.append(i)
    text=y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))
    return ' '.join(y)

transformed_sms=transform_text(input_sms)

# 2.Vectorize

vector_input=tfidf.transform([transformed_sms])

# 3.Predict

result=model.predict(vector_input)[0]

# 4.Display
predict=st.button('predict')
if predict:
    if result==1:
        st.header('Spam')
    else:
        st.header('Not Spam')