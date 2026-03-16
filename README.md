# 🛒 Supermarket Chatbot using NLP

A simple **Natural Language Processing (NLP) based chatbot** that helps users interact with a supermarket system.
The chatbot understands customer queries such as greetings, product search, availability, delivery, payment issues, and more.

It uses **TF-IDF Vectorization** and **Logistic Regression** to classify user intent and return the appropriate response.

---

## 📌 Project Overview

This chatbot is designed to simulate a **customer service assistant for a supermarket**.
Users can ask questions like:

* "Do you have rice?"
* "Is milk available?"
* "Payment issue"
* "Thanks"
* "Bye"

The model predicts the **intent** of the user and responds with a suitable reply.

---

## 🧠 Technologies Used

* Python
* Pandas
* NumPy
* NLTK
* Scikit-learn
* TF-IDF Vectorizer
* Logistic Regression
* Matplotlib
* Seaborn

---

## 📂 Dataset

The dataset contains **6000 rows** with the following columns:

| Column   | Description           |
| -------- | --------------------- |
| question | User query            |
| response | Bot response          |
| intent   | Category of the query |

Example:

| question          | response                           | intent         |
| ----------------- | ---------------------------------- | -------------- |
| Hello             | Hello! Welcome to our supermarket. | greeting       |
| Do you have rice? | Yes, rice is available.            | product_search |
| Bye               | Thank you for shopping with us.    | goodbye        |

---

## ⚙️ Project Workflow

### 1️⃣ Data Loading

The dataset is loaded using **Pandas**.

```python
data = pd.read_csv("supermarket chatbot.csv")
```

---

### 2️⃣ Text Preprocessing

Steps performed:

* Convert text to lowercase
* Remove punctuation
* Tokenization
* Remove stopwords
* Stemming

Example function:

```python
def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = nltk.word_tokenize(text)
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return " ".join(words)
```

---

### 3️⃣ Feature Extraction

TF-IDF converts text into numerical vectors.

```python
vectorizer = TfidfVectorizer()
x = vectorizer.fit_transform(data["clean_questions"])
```

---

### 4️⃣ Model Training

A **Logistic Regression classifier** is trained to predict the intent.

```python
model = LogisticRegression()
model.fit(x, y)
```

---

### 5️⃣ Chatbot Response System

The chatbot:

1. Cleans user input
2. Converts input into TF-IDF vector
3. Predicts the intent
4. Returns a response from the dataset

Example:

```python
predicted_intent = model.predict(user_vector)[0]
reply = get_response(predicted_intent)
```

---

## 💬 Chatbot Example

```
🤝 Welcome to our chatbot 🛒

You: Hello
Bot: Hello! Welcome to our supermarket. How can I help you today?

You: Is milk available?
Bot: Yes, milk is currently in stock.

You: Bye
Bot: Thank you for shopping with us. Have a great day!
```

---

## 🚀 How to Run the Project


▶️ How to Run the Project

Install required libraries

    pip install pandas numpy nltk scikit-learn matplotlib seaborn

Download NLTK resources

     import nltk
     nltk.download('punkt')
     nltk.download('stopwords')
     nltk.download('wordnet')

Place the dataset file in your project folder.

    supermarket chatbot.csv

Run the Python script or Jupyter Notebook.

---

## 📊 Future Improvements

* More data collect for good performace of **chatbot**
* Add **Deep Learning models (LSTM / BERT)**
* Build a **web interface using Flask or Streamlit**
* Connect to **real supermarket databases**
* Add **voice-based interaction**

---


⭐ If you like this project, please consider **starring the repository**.
