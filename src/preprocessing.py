import re
import emoji
import string
import pandas as pd
import string
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

#Elimina comentarios duplicados de  un conjunto.
def eliminar_duplicados_individuales(df):
    return df.drop_duplicates(subset=['text']).copy()


#Elimina comentarios que se repiten entre train/dev/test, priorizando train.
def eliminar_duplicados_entre_conjuntos(train, dev, test):
    train = train.copy()
    dev = dev.copy()
    test = test.copy()

    train['origen'] = 'train'
    dev['origen'] = 'dev'
    test['origen'] = 'test'

    all_data = pd.concat([train, dev, test], ignore_index=True)
    all_data = all_data.drop_duplicates(subset=['text'], keep='first')

    train_final = all_data[all_data['origen'] == 'train'].drop(columns=['origen'])
    dev_final = all_data[all_data['origen'] == 'dev'].drop(columns=['origen'])
    test_final = all_data[all_data['origen'] == 'test'].drop(columns=['origen'])

    return train_final, dev_final, test_final


#Convierte emojis a un token de texto único.
def limpiar_emoji_texto(texto):
    texto = emoji.demojize(str(texto))
    texto = re.sub(r':{1,2}', ' ', texto)
    return texto.strip()


#Pasa el texto a minúsculas.
def aplicar_lowercase(df, columna='text'):
    df = df.copy()
    df[columna] = df[columna].str.lower()
    return df


#Separa el texto en una lista de palabras/tokens.
def tokenizar(texto):
    return texto.split()


#Remueve puntuación de cada token, conservando el guion bajo (_) de los emojis.
def quitar_puntuacion(tokens):
    puntuacion_sin_guion = string.punctuation.replace('_', '')
    tabla = str.maketrans('', '', puntuacion_sin_guion)
    return [t.translate(tabla) for t in tokens if t.translate(tabla) != '']

PALABRAS_NEGACION = {'not', 'no', 'never', 'none', 'nobody', 'nothing', 'nor', 'cant', 'cannot', 'neither'}
STOP_WORDS_PERSONALIZADAS = ENGLISH_STOP_WORDS - PALABRAS_NEGACION

#Remueve stopwords en inglés usando la lista de sklearn.
def quitar_stopwords(tokens):
    return [t for t in tokens if t not in STOP_WORDS_PERSONALIZADAS]