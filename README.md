📚 Book Recommendation System

An intelligent Book Recommendation System built using Python, Machine Learning, and Streamlit.
This project suggests books to users based on their reading preferences and similarity with other readers or books, making it easier to discover new titles you'll love.

🚀 Features

📖 Recommends books based on user input or similar titles

🤖 Uses cosine similarity / collaborative filtering for recommendations

🧠 Machine Learning model trained on real book data

🎨 Interactive Streamlit web app interface

🔍 Displays book covers, authors, and ratings (if available)

🧰 Tech Stack

Frontend: Streamlit

Backend: Python

Libraries:
pandas, numpy, scikit-learn, pickle, streamlit

Dataset: Book ratings and metadata (e.g., from Kaggle / custom dataset)

⚙️ Installation & Setup
1️⃣ Clone the Repository
git clone https://github.com/Cleri21/book-recommendation-system-.git
cd book-recommendation-system-

2️⃣ Create Virtual Environment
python -m venv venv
venv\Scripts\activate   # On Windows
# or
source venv/bin/activate  # On Mac/Linux

3️⃣ Install Dependencies
pip install -r requirements.txt

4️⃣ Run the Streamlit App
streamlit run app.py


Then open the URL shown in your terminal (usually http://localhost:8501
).

🧠 How It Works

The dataset is processed to create a user-item matrix.

Cosine similarity is calculated between books.

When a user enters a book title, the system finds similar books based on this similarity score.

The top recommendations are displayed via Streamlit.

📸 Example Output
Input Book	Recommendations
Harry Potter and the Sorcerer’s Stone	The Hobbit, Percy Jackson, Eragon, etc.
🧾 Requirements

If you don’t have a requirements.txt file yet, create one with:

pandas
numpy
scikit-learn
streamlit
pickle-mixin

🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you’d like to improve.

🪪 License

This project is licensed under the MIT License
.
