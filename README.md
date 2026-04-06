
# ETL e Análise de Fundos Abertos

Este projeto realiza o download, processamento e análise de dados públicos de fundos abertos da CVM.

## Pré-requisitos

-   Python 3.x
    
-   pip
    

## Instalação

1.  Clone o repositório:
    
    bash
    
    `git clone https://github.com/funandmemes/etl-cvm.git`
    `cd  <NOME_DO_REPOSITORIO>`
    
2.  Instale as dependências:
    
    bash
    
    `pip install -r requirements.txt`
    

## Download dos dados

Os dados do Informe Diário da CVM podem ser baixados e preparados com:

bash

`python download.py`

Isso gera os arquivos CSV brutos para uso no ETL.

## Processamento (ETL)

Para processar os dados e gerar features prontas para análise/modelagem:

bash

`python etl.py`

O ETL realiza:

-   Limpeza de dados (datas, feriados, duplicidades, outliers)
    
-   Construção de features de retorno, volatilidade, drawdown e PL
    
-   Defasagem mínima de 1 dia útil para evitar vazamento
    
-   Normalização de fluxo por PL defasado
    

## Estrutura de arquivos

-   `download.py`  → baixa e descompacta arquivos do portal CVM
    
-   `etl.py`  → realiza limpeza e transformação dos dados
    
-   `requirements.txt`  → bibliotecas Python necessárias