import numpy as np
import pandas as pd
import pickle
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Embedding, LSTM,Input
from keras.utils import to_categorical
from keras.preprocessing.sequence import pad_sequences
Tokenizer = tf.keras.preprocessing.text.Tokenizer

file=open("blue_castle.txt","r")

#======storing the whole file in a list======
li1=[]
for i in file:
    li1.append(i)

#===== converting the list into a single string =====
df1=''.join(li1)
print(df1)
file.close()

#=== replacing the unnecessary puncuations with spaces +=====+==
df1=df1.replace("\n"," ").replace("\r"," ").replace('"'," ")
df1=df1.split() #==== split function Splits the entire text into individual words and store it in list datatype ======
df1=" ".join(df1) #=== Joins all the words back into a single string ===
df1[:600]
print(len(df1))

#======tokenization for converting the textual values into numerical values ======
tokenizer=Tokenizer()
tokenizer.fit_on_texts([df1])

#print(tokenizer.word_index)
seq_df1=tokenizer.texts_to_sequences([df1])[0]
seq_df1[:15]
print(len(seq_df1))

vocab_size= len(tokenizer.word_index)+1
print(vocab_size)

#===Saving the tokenizer ======
pickle.dump(tokenizer, open('token.pkl', 'wb'))

sequences = []
for i in range(2, len(seq_df1)):
    words = seq_df1[i-2:i+1]
    sequences.append(words)
print("Length of sequences:", len(sequences))
# ++++++ Padding all sequences to equal length ++++
sequences = pad_sequences(sequences,padding='pre')
print(sequences[:10])

X=[] #+=== it iwll be my input part 
Y=[] #==== this will be my target/output part

for i in sequences:
    X.append(i[:2])
    Y.append(i[2])

X=np.array(X)
Y=np.array(Y)
print("input: ",X)
print("Output: ",Y)

#=== converting each words numerical ID of the output into one hot encoded 0 and 1 ========
Y=to_categorical(Y,num_classes=vocab_size)
print(Y[:5])
 #==== displays only the first 5 rows of your one-hot encoded output.======

# Creating a model
model=Sequential()
model.add(Input(shape=(2,)))
model.add(Embedding(input_dim=vocab_size,output_dim=10))
model.add(LSTM(100,return_sequences=True))
model.add(LSTM(100))
model.add(Dense(100,activation='relu'))
model.add(Dense(vocab_size,activation='softmax'))
model.summary()

from keras.callbacks import ModelCheckpoint
chccechpoint=ModelCheckpoint('next_word.h5',monitor='loss',verbose=1,save_best_only=True)
# 'next_word.h5'	Name of the file where the model will be saved.
# monitor='loss'	Tracks the training loss after each epoch.
# verbose=1	        Displays a message whenever the model is saved.
	
model.compile(optimizer='Adam',loss='categorical_crossentropy',)
history=model.fit(X,Y,epochs=10,batch_size=64,callbacks=[chccechpoint])
print(history)

#+=== prediction part =====
from keras.models import load_model
import numpy as np 


model=load_model('next_word.h5')
with open('token.pkl', 'rb') as file:
    tokenizer = pickle.load(file)

def tokenize_predict(model,tokenizer,text):
    sequence= tokenizer.texts_to_sequences([text])
    sequence=np.array(sequence)
    pred=np.argmax(model.predict(sequence,verbose=0),axis=1)[0]
    word_pred=""

    for key,values in tokenizer.word_index.items():
        if values==pred:
            predicted_word=key
            break

    print(predicted_word)
    return predicted_word

while(True):
  text = input("Enter your line:")

  if text == "0":
    print("Execution completed....")
    break
  
  else:
    try:
      text = text.split(" ")
      text = text[-2:]
      print(text)
      tokenize_predict(model, tokenizer, text)

    except Exception as e:
       print("Error occured: ",e)
       continue




