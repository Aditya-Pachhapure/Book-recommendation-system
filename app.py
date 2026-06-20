import streamlit as st 
import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


st.title('Book Recommendation system')

with open('books.pickle' , 'rb') as b:
    data = pickle.load(b)

tf_matrix = pickle.load(open('tf_matrix.pickle', 'rb'))

books = data['Book-Title'].values

sample = data.copy()


def recommend(book_title , n = 5):
    index_lst = sample[sample['Book-Title'] == book_title].index

    if len(index_lst)==0:
        return None
    
    index = index_lst[0]

    scores = cosine_similarity(tf_matrix[index] , tf_matrix).flatten()

    sorted_idx = np.argsort(scores)[::-1]

    top = sorted_idx[1:n+1]

    return sample.iloc[top][['Book-Title' , 'Book-Author']]





selected_book = st.selectbox('Enter the book name' , books) 

if st.button('Recommend'):
    results = recommend(selected_book)

    if results is None:
        st.error('Book Not found')

    else: 
        st.write('The Recommended books are :')
        st.dataframe(results , hide_index = True)
