import requests
import re
from datetime import datetime, timedelta
import zipfile
import io
import os
import sys

# URLs base
URL_INF_DIARIO = 'https://dados.cvm.gov.br/dados/FI/DOC/INF_DIARIO/DADOS/'
URL_CADASTRO_FI = 'https://dados.cvm.gov.br/dados/FI/CAD/DADOS/cad_fi.csv'
URL_REGISTRO = 'https://dados.cvm.gov.br/dados/FI/CAD/DADOS/registro_fundo_classe.zip'

# Diretórios
DIR_INF_DIARIO = "inf_diario"
DIR_CADASTRO = "cadastro"

os.makedirs(DIR_INF_DIARIO, exist_ok=True)
os.makedirs(DIR_CADASTRO, exist_ok=True)

def baixar_zip(url: str) -> bytes:
    """Baixa um arquivo ZIP e retorna os bytes"""
    for tentativa in range(2):
        try:
            resposta = requests.get(url)
            resposta.raise_for_status()
            return resposta.content
        except Exception:
            if tentativa == 1:
                sys.exit(1)

def extrair_zip(bytes_zip: bytes, diretorio_saida=""):
    """Extrai arquivos CSV de um ZIP"""
    os.makedirs(diretorio_saida, exist_ok=True)
    arquivos_extraidos = []

    with zipfile.ZipFile(io.BytesIO(bytes_zip)) as zip_ref:
        for info_arquivo in zip_ref.infolist():
            # Filtra apenas registro_classe.csv no cadastro
            if diretorio_saida == DIR_CADASTRO and "registro_classe.csv" not in info_arquivo.filename:
                continue

            if info_arquivo.filename.endswith(".csv"):
                with zip_ref.open(info_arquivo.filename) as f:
                    dados = f.read()

                caminho_saida = os.path.join(diretorio_saida, os.path.basename(info_arquivo.filename))
                with open(caminho_saida, 'wb') as arquivo_saida:
                    arquivo_saida.write(dados)

                arquivos_extraidos.append(os.path.basename(info_arquivo.filename))

    return arquivos_extraidos

def obter_data_mais_recente(url_base):
    """Obtém a data mais recente disponível no diretório INF_DIARIO"""
    resposta = requests.get(url_base)
    resposta.raise_for_status()

    html = resposta.text
    padrao = re.compile(r"inf_diario_fi_(\d{6})\.zip")
    datas_encontradas = padrao.findall(html)

    if not datas_encontradas:
        return None

    datas_convertidas = [datetime.strptime(d, "%Y%m") for d in datas_encontradas]
    return max(datas_convertidas)

def baixar_ultimos_24_meses_inf_diario():
    """Baixa e extrai os últimos 24 meses de informes diários"""
    data_atual = obter_data_mais_recente(URL_INF_DIARIO)

    if not data_atual:
        return

    for i in range(24, 0, -1):
        ano_mes = data_atual.strftime("%Y%m")
        url = f"{URL_INF_DIARIO}inf_diario_fi_{ano_mes}.zip"

        try:
            bytes_zip = baixar_zip(url)
            arquivos = extrair_zip(bytes_zip, DIR_INF_DIARIO)

            print(f"Baixando inf_diario... ({25 - i}/24)")
            for arquivo in arquivos:
                print(f"Extraído: {arquivo}")

        except Exception:
            sys.exit(1)

        primeiro_dia_mes = data_atual.replace(day=1)
        data_atual = primeiro_dia_mes - timedelta(days=1)

def baixar_arquivos_cadastro():
    """Baixa arquivos de cadastro (cad_fi e registro_classe)"""

    # cad_fi.csv
    try:
        print('Baixando cadastro...')
        resposta = requests.get(URL_CADASTRO_FI)
        resposta.raise_for_status()

        caminho = os.path.join(DIR_CADASTRO, "cad_fi.csv")
        with open(caminho, "wb") as f:
            f.write(resposta.content)

        print("Extraído: cad_fi.csv")

    except Exception:
        sys.exit(1)

    # registro_classe.csv
    try:
        bytes_zip = baixar_zip(URL_REGISTRO)
        arquivos = extrair_zip(bytes_zip, DIR_CADASTRO)

        for arquivo in arquivos:
            print(f"Extraído: {arquivo}")

    except Exception:
        sys.exit(1)

if __name__ == "__main__":
    baixar_ultimos_24_meses_inf_diario()
    baixar_arquivos_cadastro()