# 🏨 Predição de Cancelamento de Reservas Hoteleiras

Projeto desenvolvido para a disciplina de Estatística e Probabilidade.

## 📋 Descrição

Análise de um dataset real com 119.390 reservas de dois hotéis portugueses (2015–2017).
O objetivo é prever se uma reserva será cancelada ou não, utilizando técnicas de
análise exploratória, probabilidade e machine learning.

## 📂 Estrutura do Projeto
├── app.ipynb              # Notebook com toda a análise
├── dashboard.py           # Dashboard interativo (Streamlit)
├── hotel_bookings.csv     # Dataset
└── README.md              # Este arquivo
## 🔍 O que foi feito

- Limpeza e tratamento dos dados
- Análise Exploratória de Dados (EDA)
- Teorema de Bayes implementado manualmente
- Árvore de Decisão
- Random Forest
- Dashboard interativo com Streamlit

## 📊 Resultados

| Modelo | Acurácia |
|---|---|
| Naive Bayes | ~60% |
| Árvore de Decisão | 81,3% |
| Random Forest | 81,2% |

## ▶️ Como Rodar

1. Clone o repositório
2. Instale as dependências:pip install pandas numpy matplotlib seaborn scikit-learn streamlit
3. Rode o dashboard: streamlit run dashboard.py

## 📁 Dataset

Fonte: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand

## 👥 Equipe

1. João Paulo Koury de Mendonça