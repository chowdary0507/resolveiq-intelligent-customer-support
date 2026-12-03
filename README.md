# Intelligent Customer Support Ticket Classification & Routing System

## Project Overview

This project uses Machine Learning and rule-based business logic to automatically classify customer support messages and recommend the appropriate support department and ticket priority.

The goal is to reduce manual ticket categorization and demonstrate how Natural Language Processing (NLP) can support customer service operations.

## Key Features

- **Customer Intent Classification:** Predicts the customer's intent from their message.
- **Text Preprocessing:** Cleans and normalizes customer messages.
- **TF-IDF Vectorization:** Converts text into numerical features using unigrams and bigrams.
- **Machine Learning Classification:** Uses Linear Support Vector Classification (Linear SVM).
- **Department Routing:** Maps predicted intents to relevant support departments.
- **Priority Recommendation:** Assigns High, Medium, or Low priority using predefined business rules.
- **Interactive Interface:** Provides a Streamlit application for testing customer messages.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Linear SVM
- Streamlit
- Joblib
- Git and GitHub

## Dataset

The project uses the **Bitext Customer Support LLM Chatbot Training Dataset**, containing approximately 26,872 customer-support message examples.

Dataset details:
- 27 customer intents
- 11 support categories
- Customer messages used as model input
- Intent labels used as prediction targets

**Important:** The dataset is synthetically generated. Therefore, the evaluation results should not be interpreted as proven performance on real-world customer support tickets.

## Model Evaluation

The models were evaluated using a separate held-out test dataset.

| Model | Validation Accuracy |
|---|---:|
| Logistic Regression | 98.98% |
| Linear SVM | 99.10% |

**Final Linear SVM Test Accuracy: 99.23%**

The final test set contained 4,032 examples.

These results reflect performance on this synthetic dataset and may not generalize to real customer messages.

## Business Routing Logic

The predicted intent is mapped to a support category and department.

Examples:

| Intent | Category | Department | Priority |
|---|---|---|---|
| track_order | ORDER | Order Management | Medium |
| payment_issue | PAYMENT | Payment Support | High |
| get_refund | REFUND | Refund Support | Medium |
| recover_password | ACCOUNT | Account Support | Low |
| complaint | FEEDBACK | Customer Relations | High |

Priority is assigned using predefined rules, not by the trained ML model. These rules represent demonstration business policies.

## Project Structure

```text
intelligent-customer-support-routing/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── tfidf_vectorizer.pkl
│   ├── logistic_regression.pkl
│   └── linear_svm.pkl
│
├── src/
│   ├── data_preparation.py
│   ├── text_preprocessing.py
│   ├── tfidf_features.py
│   ├── train_logistic_regression.py
│   ├── train_linear_svm.py
│   ├── evaluate_model.py
│   └── business_routing.py
│
├── requirements.txt
└── README.md
```

The structure above highlights the main project components. Additional exploratory scripts and generated files may also be present.

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/chowdary0507/intelligent-customer-support-routing.git
```

### 2. Open the project folder

```bash
cd intelligent-customer-support-routing
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
streamlit run app/app.py
```

The application will open in your browser.

**Note:** The trained model and TF-IDF files must be available in the `models/` directory. The raw dataset is not included in the Git repository.

## Future Improvements

- Evaluate the model on real-world customer support messages.
- Improve handling of ambiguous customer messages.
- Explore more robust text representations.
- Refine priority rules using actual business requirements.
- Add ticket storage and historical analysis.

## Author

B.Tech Computer Science Engineering  
Data Science and Machine Learning Specialization
