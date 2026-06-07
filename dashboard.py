import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title='Hotel Cancellations', layout='wide')

st.title('🏨 Predição de Cancelamento de Reservas Hoteleiras')
st.markdown('Dataset com 119.197 reservas de dois hotéis portugueses entre 2015 e 2017.')

# ── CARREGAR DADOS ──────────────────────────────────────────────────────────
@st.cache_data
def carregar_dados():
    df = pd.read_csv('hotel_bookings.csv')
    df = df.drop(columns=['reservation_status', 'reservation_status_date'])
    df['children'] = df['children'].fillna(0)
    df['country'] = df['country'].fillna('Unknown')
    df['agent'] = df['agent'].fillna(0)
    df['company'] = df['company'].fillna(0)
    df = df[df['adr'] >= 0]
    df = df[df['adults'] <= 10]
    df = df[(df['adults'] + df['children'] + df['babies']) > 0]
    df['total_nights'] = df['stays_in_weekend_nights'] + df['stays_in_week_nights']
    df['total_guests'] = df['adults'] + df['children'] + df['babies']
    df['room_changed'] = (df['reserved_room_type'] != df['assigned_room_type']).astype(int)
    return df

df = carregar_dados()

# ── SEÇÃO 1: ANÁLISE DOS DADOS ──────────────────────────────────────────────
st.header('📊 Seção 1 — Análise dos Dados')

col1, col2, col3 = st.columns(3)
col1.metric('Total de Reservas', f"{len(df):,}")
col2.metric('Taxa de Cancelamento', f"{df['is_canceled'].mean()*100:.1f}%")
col3.metric('Cancelamentos', f"{df['is_canceled'].sum():,}")

st.subheader('Distribuição de Cancelamentos por Tipo de Hotel')
fig, ax = plt.subplots(figsize=(5, 3))
sns.barplot(data=df, x='hotel', y='is_canceled', ax=ax)
ax.set_ylabel('Taxa de Cancelamento')
ax.set_xlabel('')
st.pyplot(fig)

st.subheader('Taxa de Cancelamento por Mês')
fig, ax = plt.subplots(figsize=(8, 3))
sns.barplot(data=df, x='arrival_date_month', y='is_canceled', ax=ax,
            order=['January','February','March','April','May','June',
                   'July','August','September','October','November','December'])
ax.set_ylabel('Taxa de Cancelamento')
ax.set_xlabel('')
plt.xticks(rotation=45)
st.pyplot(fig)

st.subheader('Lead Time por Cancelamento')
fig, ax = plt.subplots(figsize=(5, 3))
sns.boxplot(data=df, x='is_canceled', y='lead_time', ax=ax)
ax.set_xlabel('0 = Não cancelou | 1 = Cancelou')
ax.set_ylabel('Lead Time (dias)')
st.pyplot(fig)

st.subheader('Taxa de Cancelamento por Tipo de Depósito')
fig, ax = plt.subplots(figsize=(5, 3))
sns.barplot(data=df, x='deposit_type', y='is_canceled', ax=ax)
ax.set_ylabel('Taxa de Cancelamento')
ax.set_xlabel('')
st.pyplot(fig)

st.subheader('Pedidos Especiais vs Cancelamento')
fig, ax = plt.subplots(figsize=(5, 3))
sns.barplot(data=df, x='total_of_special_requests', y='is_canceled', ax=ax)
ax.set_ylabel('Taxa de Cancelamento')
ax.set_xlabel('Número de Pedidos Especiais')
st.pyplot(fig)

st.subheader('Hóspede Novo vs Repetido')
fig, ax = plt.subplots(figsize=(5, 3))
sns.barplot(data=df, x='is_repeated_guest', y='is_canceled', ax=ax)
ax.set_ylabel('Taxa de Cancelamento')
ax.set_xlabel('0 = Novo | 1 = Repetido')
st.pyplot(fig)

# ── TREINAR MODELOS ─────────────────────────────────────────────────────────
@st.cache_resource
def treinar_modelos(df):
    features = ['lead_time', 'total_of_special_requests', 'is_repeated_guest',
                'hotel', 'meal', 'market_segment', 'deposit_type', 'customer_type',
                'stays_in_weekend_nights', 'stays_in_week_nights', 'adults',
                'previous_cancellations', 'booking_changes', 'adr']

    X = df[features].copy()
    y = df['is_canceled']

    cat_cols = ['hotel', 'meal', 'market_segment', 'deposit_type', 'customer_type']
    le_dict = {}
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        le_dict[col] = le

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    dt = DecisionTreeClassifier(max_depth=10, random_state=42)
    dt.fit(X_train, y_train)

    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    rf.fit(X_train, y_train)

    return dt, rf, le_dict

dt, rf, le_dict = treinar_modelos(df)

# ── SEÇÃO 2: CLASSIFICAÇÃO ───────────────────────────────────────────────────
st.header('🤖 Seção 2 — Classificação Probabilística')
st.markdown('Preencha os dados de uma reserva e veja a predição dos três modelos.')

col1, col2 = st.columns(2)

with col1:
    lead_time = st.slider('Lead Time (dias)', 0, 500, 90)
    adr = st.slider('Diária Média — ADR (€)', 0, 500, 100)
    special_requests = st.slider('Pedidos Especiais', 0, 5, 0)
    prev_cancellations = st.slider('Cancelamentos Anteriores', 0, 10, 0)

with col2:
    hotel = st.selectbox('Tipo de Hotel', ['City Hotel', 'Resort Hotel'])
    deposit_type = st.selectbox('Tipo de Depósito', ['No Deposit', 'Non Refund', 'Refundable'])
    repeated_guest = st.selectbox('Hóspede Repetido', [0, 1], format_func=lambda x: 'Sim' if x == 1 else 'Não')
    meal = st.selectbox('Refeição', ['BB', 'HB', 'FB', 'SC'])
    market_segment = st.selectbox('Segmento de Mercado', ['Online TA', 'Offline TA/TO', 'Direct', 'Corporate', 'Groups'])
    customer_type = st.selectbox('Tipo de Cliente', ['Transient', 'Contract', 'Group', 'Transient-Party'])

# ── PREDIÇÃO ─────────────────────────────────────────────────────────────────
def gaussiana(x, media, std):
    return (1 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - media) / std) ** 2)

cancelados = df[df['is_canceled'] == 1]
nao_cancelados = df[df['is_canceled'] == 0]
p_cancel = df['is_canceled'].mean()
p_nao_cancel = 1 - p_cancel

stats = {}
for feat in ['lead_time', 'total_of_special_requests', 'is_repeated_guest']:
    stats[feat] = {
        1: {'mean': cancelados[feat].mean(), 'std': cancelados[feat].std()},
        0: {'mean': nao_cancelados[feat].mean(), 'std': nao_cancelados[feat].std()}
    }

if st.button('🔍 Prever Cancelamento'):

    p_x_cancel = (gaussiana(lead_time, stats['lead_time'][1]['mean'], stats['lead_time'][1]['std']) *
                  gaussiana(special_requests, stats['total_of_special_requests'][1]['mean'], stats['total_of_special_requests'][1]['std']) *
                  gaussiana(repeated_guest, stats['is_repeated_guest'][1]['mean'], stats['is_repeated_guest'][1]['std']))

    p_x_nao_cancel = (gaussiana(lead_time, stats['lead_time'][0]['mean'], stats['lead_time'][0]['std']) *
                      gaussiana(special_requests, stats['total_of_special_requests'][0]['mean'], stats['total_of_special_requests'][0]['std']) *
                      gaussiana(repeated_guest, stats['is_repeated_guest'][0]['mean'], stats['is_repeated_guest'][0]['std']))

    p_c = p_x_cancel * p_cancel
    p_nc = p_x_nao_cancel * p_nao_cancel
    total = p_c + p_nc
    p_c = p_c / total
    p_nc = p_nc / total

    entrada = pd.DataFrame([{
        'lead_time': lead_time,
        'total_of_special_requests': special_requests,
        'is_repeated_guest': repeated_guest,
        'hotel': le_dict['hotel'].transform([hotel])[0],
        'meal': le_dict['meal'].transform([meal])[0],
        'market_segment': le_dict['market_segment'].transform([market_segment])[0],
        'deposit_type': le_dict['deposit_type'].transform([deposit_type])[0],
        'customer_type': le_dict['customer_type'].transform([customer_type])[0],
        'stays_in_weekend_nights': 1,
        'stays_in_week_nights': 2,
        'adults': 2,
        'previous_cancellations': prev_cancellations,
        'booking_changes': 0,
        'adr': adr
    }])

    pred_dt = dt.predict(entrada)[0]
    pred_rf = rf.predict(entrada)[0]

    st.subheader('Resultados')
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('**🧮 Naive Bayes**')
        st.metric('P(Cancelar)', f'{p_c*100:.1f}%')
        st.metric('P(Não Cancelar)', f'{p_nc*100:.1f}%')
        if p_nc > p_c:
            st.success('✅ Não Cancelará')
        else:
            st.error('⚠️ Cancelará')

    with col2:
        st.markdown('**🌳 Árvore de Decisão**')
        if pred_dt == 0:
            st.success('✅ Não Cancelará')
        else:
            st.error('⚠️ Cancelará')

    with col3:
        st.markdown('**🌲 Random Forest**')
        if pred_rf == 0:
            st.success('✅ Não Cancelará')
        else:
            st.error('⚠️ Cancelará')