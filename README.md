# IMDB Movie Review Sentiment Analyzer

This project analyzes movie reviews from the IMDB dataset to predict whether a review is positive or negative. The solution involves data preprocessing, exploratory data analysis (EDA), and training several machine learning models. A web-based interface is also created using Gradio for real-time sentiment prediction.

## Project Structure

- `main.ipynb`: The Jupyter Notebook containing all the code for data loading, preprocessing, model training, and evaluation.
- `imdb_sentiment_analysis_app.py`: A Python script to run the Gradio application for the sentiment analyzer.
- `IMDB Dataset.csv`: The dataset used for training and testing the models.
- `tfidf_vectorizer.joblib`: The saved TF-IDF vectorizer object.
- `svc_model.joblib`: The saved trained LinearSVC model.
- `README.md`: This file.
- `requirements.txt`: A list of all required Python libraries.
- `.gitignore`: Specifies files and directories to be ignored by Git.

## Key Features

- **Data Cleaning and Preprocessing**: Handles missing data, removes HTML tags, special characters, and stops words.
- **Exploratory Data Analysis (EDA)**: Visualizes word distributions and word clouds for positive and negative reviews.
- **Model Training**: Compares multiple classifiers, including Logistic Regression, Multinomial Naive Bayes, and LinearSVC.
- **Model Evaluation**: Uses confusion matrices and classification reports to evaluate model performance.
- **Hyperparameter Tuning**: Optimizes the LinearSVC model using `GridSearchCV`.
- **Inference**: Saves the best-performing model and vectorizer for future use.
- **Gradio Application**: Provides a simple web interface to test the sentiment analyzer with new movie reviews.

## Technologies Used

- **Python**: Core language for the project.
- **Pandas**: For data manipulation and analysis.
- **NLTK**: For natural language processing tasks like tokenization and stop word removal.
- **Scikit-learn**: For machine learning, including model training, evaluation, and vectorization.
- **Matplotlib & Seaborn**: For data visualization.
- **Plotly Express**: For creating interactive visualizations.
- **WordCloud**: To generate word cloud images.
- **Gradio**: For creating the user-friendly web interface.
- **Jupyter**: The development environment for the notebook.

## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
    cd your-repo-name
    ```
2.  **Create a virtual environment (optional but recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```
3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
4.  **Download NLTK resources:**
    The notebook will automatically download the necessary NLTK resources. If running the Gradio app separately, you might need to do this manually by running the `imdb_sentiment_analysis_app.py` script.

## Usage

- **To run the analysis notebook**: Open and run the `main.ipynb` file in a Jupyter environment.
- **To run the Gradio app**:
    ```bash
    python imdb_sentiment_analysis_app.py
    ```
    This will start a local server, and a link to the web interface will be provided in the terminal.

## Data Source

The dataset used in this project is the **IMDB Dataset of 50K Movie Reviews**, available on Kaggle. Make sure the `IMDB Dataset.csv` file is in the root directory of the project.