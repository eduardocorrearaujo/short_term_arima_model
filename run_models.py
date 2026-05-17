import joblib
import numpy as np
import pandas as pd 
import model_arima as ar 
import mosqlient as mosq
from epiweeks import Week
from datetime import timedelta

import matplotlib.pyplot as plt 

from dotenv import load_dotenv
import os
load_dotenv()
api_key = os.getenv("api_key")

def calcular_metricas_por_janela(array, tamanho_janela, funcoes):
    # Criar um array com as janelas deslizantes
    janelas = np.lib.stride_tricks.sliding_window_view(array, tamanho_janela)

    # Aplicar as funções de interesse em cada janela
    resultados = [func(janela, axis=0) for func in funcoes for janela in janelas]
    
    return np.array(resultados)

def get_slope(casos, axis = 0): 
     
    return np.polyfit(np.arange(0,4), casos, 1)[0]

# load data for a specific city
geocode = 3550308 # são paulo 
#geocode = 3304557 # rio de janeiro 


df_c = mosq.get_infodengue(api_key = api_key,
                            disease = 'dengue', 
                          start_date = '2010-01-01',
                          end_date = '2025-11-10',
                          geocode = geocode)

df_c.data_iniSE = pd.to_datetime(df_c.data_iniSE)


# Range to train the models 
train_start_date = '2015-01-01'
train_end_date = '2024-12-22'

# arima 
df_ar = df_c[['data_iniSE', 'casos_est']].rename(columns = {'data_iniSE': 'dates', 'casos_est':'y'})

ar.train_model(df_ar, geocode, train_start_date = train_start_date, train_end_date = train_end_date)

# apply the model 

for week in np.arange(1, 46):

    end_date = Week(2025, week).startdate() - timedelta(days = 7)
    end_date = end_date.strftime('%Y-%m-%d')

    df_apply = df_ar.loc[df_ar.dates <= pd.to_datetime(end_date)]

    df_for_arima = ar.apply_model(df_apply, geocode)