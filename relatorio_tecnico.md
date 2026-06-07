# Relatório Técnico — Predição de Cancelamento de Reservas Hoteleiras

## 1. Descrição do Dataset

- **Fonte:** Kaggle — Hotel Booking Demand
- **Link:** https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
- **Domínio:** Hotelaria
- **Período:** Julho de 2015 a Agosto de 2017
- **Instâncias:** 119.390 reservas
- **Atributos:** 32 colunas originais
- **Variável alvo:** `is_canceled` (0 = não cancelou, 1 = cancelou)
- **Hotéis:** dois hotéis portugueses — City Hotel e Resort Hotel

---

## 2. Justificativa da Escolha

O dataset foi escolhido por apresentar dados reais com volume adequado,
variável alvo binária clara, diversidade de atributos qualitativos e
quantitativos, e um problema de negócio relevante — cancelamentos de
reservas representam prejuízo direto para hotéis. Além disso, o dataset
exige tratamentos reais de limpeza, o que o torna adequado para os
objetivos do projeto.

---

## 3. Tratamentos Aplicados

### 3.1 Remoção de Data Leakage
As colunas `reservation_status` e `reservation_status_date` foram removidas
pois revelam diretamente o resultado da variável alvo, o que invalidaria
qualquer modelo preditivo.

### 3.2 Valores Ausentes
| Coluna | Nulos | Tratamento | Justificativa |
|---|---|---|---|
| `children` | 4 | Preenchido com 0 | Ausência indica sem crianças |
| `country` | 488 | Preenchido com 'Unknown' | Mantém o registro sem descartar |
| `agent` | 16.340 | Preenchido com 0 | Sem agente = reserva direta |
| `company` | 112.593 | Preenchido com 0 | Maioria sem vínculo empresarial |

### 3.3 Outliers
| Coluna | Problema | Solução |
|---|---|---|
| `adr` | Valores negativos | Removidas linhas com adr < 0 |
| `adults` | Máximo de 55 adultos | Removidas linhas com adults > 10 |
| `adults + children + babies` | 180 reservas sem hóspedes | Removidas linhas com total = 0 |

Total de registros removidos: 193 (menos de 0,2% do dataset)

### 3.4 Feature Engineering
| Feature | Descrição |
|---|---|
| `total_nights` | Soma de noites em fim de semana + dias úteis |
| `total_guests` | Soma de adultos + crianças + bebês |
| `room_changed` | 1 se o quarto atribuído foi diferente do reservado |

---

## 4. Insights da Análise Exploratória

- **Taxa global de cancelamento:** 37,1% — problema economicamente relevante
- **City Hotel vs Resort Hotel:** City Hotel cancela 41,8% vs 27,7% do Resort — perfil de negócios tem maior volatilidade
- **Lead time:** Principal preditor de cancelamento. Reservas com mais de 200 dias de antecedência cancelam 58% das vezes, enquanto reservas na última semana cancelam apenas 11%
- **Depósito Non Refund:** Paradoxalmente tem 99% de cancelamento — clientes registram cancelamento mesmo sem receber reembolso
- **Pedidos especiais:** Funciona como proxy de comprometimento. 0 pedidos → 48% de cancelamento; 5 pedidos → apenas 5%
- **Hóspedes repetidos:** Cancelam 2,5x menos que hóspedes novos (15% vs 38%)

---

## 5. Análise Probabilística — Teorema de Bayes

O Teorema de Bayes foi aplicado manualmente usando três features:
`lead_time`, `total_of_special_requests` e `is_repeated_guest`.

### Probabilidades a Priori
- P(Cancelar) = 0,3707
- P(Não Cancelar) = 0,6293

### Verossimilhanças
Para variáveis contínuas, utilizamos a densidade gaussiana:

P(x | C) = 1 / (σ√2π) × exp(-(x-μ)² / 2σ²)

Os parâmetros μ e σ foram estimados diretamente do dataset de treino,
separados por classe.

### Exemplo de Aplicação
Reserva com lead_time=200, sem pedidos especiais, hóspede novo:
- P(Cancelar | X) = 74,5%
- P(Não Cancelar | X) = 25,5%
- Predição: CANCELARÁ

---

## 6. Resultados da Classificação

| Modelo | Acurácia | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Naive Bayes | 60% | — | — | — |
| Árvore de Decisão | 81,3% | 83% | 62% | 71% |
| Random Forest | 81,2% | 86% | 59% | 70% |

### Comparação
- **Naive Bayes** tem menor acurácia pois assume independência entre
  features — violada neste dataset — e distribuição gaussiana para todas
  as variáveis
- **Árvore de Decisão** tem melhor recall (62%) — detecta mais
  cancelamentos reais, o que é mais importante para o negócio hoteleiro
- **Random Forest** tem melhor precision (86%) — quando prevê cancelamento,
  erra menos

---

## 7. Conclusões e Limitações

### Conclusões
O projeto demonstrou que é possível prever cancelamentos de reservas
hoteleiras com boa acurácia (81%) usando dados históricos. Os principais
fatores de risco identificados foram lead time elevado, ausência de
pedidos especiais, e hóspede sem histórico no hotel.

### Limitações
- O Naive Bayes apresentou underflow numérico em casos extremos
- Os modelos poderiam melhorar com tuning de hiperparâmetros
- O paradoxo do depósito Non Refund pode distorcer as métricas
- O dataset cobre apenas dois hotéis portugueses, limitando a generalização