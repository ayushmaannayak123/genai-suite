# Titanic Survival Analytics & Generative AI Suite

An end-to-end Data Science and Generative AI portfolio project, covering the full MLOps lifecycle from data engineering to deep learning.

---

## Overview

This project demonstrates the transition from traditional predictive analytics to generative AI engineering by combining data engineering, machine learning, backend development, and AI-powered automation into a single production-style pipeline.

### Features

- **ETL Pipeline & Normalized Database**
  - Cleans and preprocesses raw Titanic data.
  - Stores transformed data in a normalized SQLite database.

- **Predictive Engine**
  - Random Forest and Stacking Classifier models for survival prediction.
  - Hyperparameter tuning using GridSearchCV.
  - Model served through a FastAPI REST API.

- **Generative AI Agent**
  - Powered by **Google Gemini 2.5 Flash**.
  - Dynamically generates Python visualization code from natural language prompts.

- **Deep Learning Pipeline**
  - Uses **PyTorch** and **BigGAN** to generate synthetic passenger-style images.
  - Demonstrates integration of deep learning into a traditional ML workflow.

---

## Tech Stack

| Category | Technologies |
|----------|--------------|
| **Language** | Python 3.12 |
| **Machine Learning** | Scikit-learn |
| **Deep Learning** | PyTorch, BigGAN |
| **Backend** | FastAPI, Uvicorn |
| **Generative AI** | Google Gemini 2.5 Flash API |
| **Database** | SQLite (Normalized Schema) |
| **Visualization** | Matplotlib, Seaborn |
| **Deployment** | Docker |

---

## Key Insights

- **Top Predictive Features**
  - Passenger Sex
  - Ticket Class (Pclass)
  - Fare

- **Model Optimization**
  - Hyperparameter tuning using **GridSearchCV**
  - Final model built using a **Stacking Classifier** for improved predictive performance.

- **Database Engineering**
  - Built a normalized SQLite schema for efficient querying and analytics.

---

## Project Structure

```text
titanic-genai-portfolio/
│
├── backend/                  # FastAPI backend and trained model
│   ├── main.py
│   ├── model.pkl
│   └── ...
│
├── data/
│   ├── raw/                  # Original Titanic dataset
│   ├── gold/                 # Cleaned dataset
│   └── synthetic/            # Generated synthetic images
│
├── notebooks/
│   ├── EDA.ipynb
│   ├── Hypothesis_Testing.ipynb
│   └── Model_Training.ipynb
│
├── gemini_agent.py           # Gemini-powered visualization agent
├── biggan_generator.py       # BigGAN image generation pipeline
├── database_builder.py       # ETL + SQLite database creation
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd titanic-genai-portfolio
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

### Windows

```bash
venv\Scripts\activate
```

### Linux/macOS

```bash
source venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## Dataset

Download the Titanic dataset from Kaggle and place:

```
train.csv
```

inside:

```text
data/raw/
```

---

## Running the Project

### 1. Build the Database

```bash
python database_builder.py
```

---

### 2. Launch the FastAPI Backend

```bash
uvicorn backend.main:app --reload
```

---

### 3. Run the Gemini Visualization Agent

```bash
python gemini_agent.py
```

---

### 4. Generate Synthetic Images

```bash
python biggan_generator.py
```

---

## Project Objectives

- Build an end-to-end ML pipeline.
- Design an ETL workflow and normalized relational database.
- Deploy predictive models as REST APIs.
- Integrate Large Language Models for automated analytics.
- Explore deep learning–based synthetic image generation.
- Demonstrate production-ready software engineering practices.

---