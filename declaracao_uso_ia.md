# Declaração de Uso de Inteligência Artificial Generativa

## Ferramenta Utilizada
Claude (Anthropic) — via chat em claude.ai

---

## O que foi feito com IA

### 1. Algoritmos de Classificação (Árvore de Decisão e Random Forest)
A IA auxiliou na estruturação do código de treinamento e avaliação dos modelos,
incluindo a configuração dos parâmetros `max_depth` e `n_estimators`, e a
geração das métricas de avaliação (classification_report e confusion_matrix).

### 2. Dashboard Interativo (Streamlit)
A IA auxiliou na construção do arquivo `dashboard.py`, incluindo a estrutura
geral do dashboard, a integração dos modelos com a interface, e a criação
dos sliders e selectboxes para entrada de dados do usuário.

---

## Objetivo de Aprendizado

O uso da IA teve como objetivo acelerar a implementação das partes técnicas
mais complexas, permitindo que o foco do aprendizado fosse direcionado para
a compreensão dos conceitos — como o funcionamento interno dos algoritmos,
a interpretação das métricas de avaliação e a lógica do Teorema de Bayes,
que foi implementado manualmente sem auxílio de bibliotecas externas.

---

## Dificuldades que Justificaram o Uso

- Dificuldade em estruturar o código do Streamlit, por ser uma biblioteca
  nova e nunca utilizada antes pela equipe
- Dúvidas sobre os parâmetros corretos para configurar os modelos de
  classificação sem causar overfitting
- Dificuldade em integrar os três modelos numa interface única e funcional

---

## O que foi feito sem auxílio de IA

- Escolha e justificativa do dataset
- Tratamento e limpeza dos dados com justificativas técnicas
- Análise exploratória e interpretação dos gráficos
- Implementação manual do Teorema de Bayes
- Interpretação de todas as métricas e resultados
- Conclusões e insights do projeto