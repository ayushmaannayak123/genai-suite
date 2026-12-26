# Titanic Survival Analytics and Generative AI Suite

A data science project built around the Titanic dataset. It cleans the data, tests hypotheses, compares models and serves survival predictions through a FastAPI backend with a small web page. Two separate experiments try out generative AI: a Gemini agent that writes its own charts, and a BigGAN image generator.

## What is in it

- **ETL**: cleans the raw Kaggle data and splits it into four SQLite tables (passengers, journey, family, survival).
- **Analysis**: exploratory charts and hypothesis tests in a notebook.
- **Model comparison**: logistic regression, random forest, gradient boosting and a stacking ensemble, plus tuning with GridSearchCV.
- **Prediction API and web page**: FastAPI serves a random forest, and a plain HTML and JavaScript page calls it.
- **Gemini chart agent**: sends the column names to Gemini 2.5 Flash, gets plotting code back and runs it.
- **BigGAN demo**: generates sample images (a tabby cat and a golden retriever) with pretrained PyTorch weights. It is separate from the Titanic data.

## Results

From `notebooks/02_model_training.ipynb`:

| Model | Accuracy | Measured on |
|---|---|---|
| Gradient boosting | 82.4% | 5-fold cross-validation |
| Logistic regression | 79.2% | 5-fold cross-validation |
| Random forest | 78.8% | 5-fold cross-validation |
| Stacking ensemble | 82.1% | Held-out test set |
| Tuned random forest | 80.5% | Held-out test set |

## Project structure

```text
genai-suite/
├── backend/
│   ├── main.py               # FastAPI prediction API
│   ├── train_model.py        # trains and saves the random forest
│   └── requirements.txt      # packages for the API only
├── frontend/                 # web page that calls the API
├── data/
│   ├── gold/                 # cleaned dataset
│   └── synthetic/            # list of generated images
├── notebooks/
│   ├── etl_pipeline.py       # raw CSV to cleaned dataset
│   ├── 01_eda_and_testing.ipynb
│   └── 02_model_training.ipynb
├── database_builder.py       # builds the SQLite tables
├── gemini_agent.py           # Gemini chart agent
├── biggan_generator.py       # BigGAN demo
└── requirements.txt          # packages for everything
```

## Setup

```bash
git clone https://github.com/ayushmaannayak123/genai-suite.git
cd genai-suite

python -m venv venv
venv\Scripts\activate           # macOS/Linux: source venv/bin/activate

pip install -r backend/requirements.txt
```

That covers the API and the notebooks' main packages. For the Gemini and BigGAN scripts, run `pip install -r requirements.txt` instead. It downloads PyTorch, so it is much larger.

Download `train.csv` from the Kaggle Titanic competition and put it in `data/raw/`.

## Run the prediction app

```bash
cd backend
python train_model.py
uvicorn main:app --reload
```

Then open `frontend/index.html` in a browser.

## Run the other parts

Run these from the project root:

```bash
python notebooks/etl_pipeline.py    # rebuild the cleaned dataset
python database_builder.py          # build data/gold/titanic.db
python biggan_generator.py          # generate the sample images
```

The Gemini agent needs a free API key from Google AI Studio:

```bash
set GEMINI_API_KEY=your-key         # PowerShell: $env:GEMINI_API_KEY="your-key"
python gemini_agent.py
```

It runs the code Gemini returns directly on your machine, so only use it locally.
