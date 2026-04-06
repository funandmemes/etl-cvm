# ================================
# --- IMPORTAÇÕES ---
# ================================
import os
import re
import glob

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, auc, roc_auc_score, precision_recall_curve
from sklearn.model_selection import TimeSeriesSplit
import shap

# ================================
# --- FUNÇÕES UTILITÁRIAS ---
# ================================

# --- PR-AUC para desbalanceamento ---
def calcular_pr_auc(y_true, y_prob):
    precisao, recall, _ = precision_recall_curve(y_true, y_prob)
    return auc(recall, precisao)

# --- Normalização de CNPJ ---
def normalizar_cnpj(cnpj):
    if pd.isna(cnpj):
        return ""
    cnpj = re.sub(r"\D", "", str(cnpj))
    return cnpj.zfill(14)

# --- Consolidação de CSVs ---
def consolidar_csvs(pasta="inf_diario", padrao="inf_diario_*.csv", arquivo_saida="inf_diario_consolidado.csv"):
    caminhos = os.path.join(pasta, padrao)
    arquivos = glob.glob(caminhos)
    if not arquivos:
        print("Nenhum arquivo encontrado!")
        return pd.DataFrame()
    print(f"{len(arquivos)} arquivos encontrados na pasta '{pasta}'")
    dfs = []
    for i, f in enumerate(arquivos, 1):
        df = pd.read_csv(f, sep=";", encoding="latin1", low_memory=False)
        dfs.append(df)
        print(f"Lido {i}/{len(arquivos)}: {f}")
    print("Consolidando arquivos...")
    df_consolidado = pd.concat(dfs, ignore_index=True)
    return df_consolidado

# --- Filtrar fundos de ações abertos ---
def filtrar_fundos_acoes_abertos(df=None, arquivo_saida="inf_diario_acoes.csv",
                                 cadastro_fi="cadastro/cad_fi.csv",
                                 registro_classe="cadastro/registro_classe.csv"):
    if df is None:
        df = pd.read_csv("inf_diario_consolidado.csv", sep=";", encoding="latin1")

    df['CNPJ_FUNDO_CLASSE'] = df['CNPJ_FUNDO_CLASSE'].apply(normalizar_cnpj)

    cad_fi = pd.read_csv(cadastro_fi, sep=";", encoding="latin1", dtype=str)
    reg_classe = pd.read_csv(registro_classe, sep=";", encoding="latin1", dtype=str)
    
    cad_fi['CNPJ_FUNDO'] = cad_fi['CNPJ_FUNDO'].apply(normalizar_cnpj)
    reg_classe['CNPJ_Classe'] = reg_classe['CNPJ_Classe'].apply(normalizar_cnpj)
    
    fundos_acoes_cad = set(
        cad_fi.loc[
            (cad_fi['CLASSE'].str.strip().str.lower() == 'ações') &
            (cad_fi['CONDOM'].str.strip().str.lower() == 'aberto'),
            'CNPJ_FUNDO'
        ]
    )
    fundos_acoes_reg = set(
        reg_classe.loc[
            (reg_classe['Classificacao'].str.strip().str.lower() == 'ações') &
            (reg_classe['Forma_Condominio'].str.strip().str.lower() == 'aberto'),
            'CNPJ_Classe'
        ]
    )
    fundos_acoes = fundos_acoes_cad.union(fundos_acoes_reg)
    df_filtrado = df[df['CNPJ_FUNDO_CLASSE'].isin(fundos_acoes)].copy()
    
    df_filtrado.to_csv(arquivo_saida, sep=";", index=False)
    print(f"{len(df_filtrado)} registros de fundos de ações abertos filtrados e salvos em '{arquivo_saida}'")
    return df_filtrado

# --- z-score ---
def z_score(serie, janela):
    return (serie - serie.shift(1).rolling(janela).mean()) / serie.shift(1).rolling(janela).std()

# ================================
# --- FUNÇÕES DE FEATURE ENGINEERING ---
# ================================

def calcular_retornos(df):
    for w in [21, 63, 126]:
        df[f'retorno_{w}d'] = df.groupby('CNPJ_FUNDO_CLASSE')['VL_QUOTA'].pct_change(w).shift(1)
        df[f'retorno_{w}d_rel'] = df[f'retorno_{w}d'] - df.groupby('DT_COMPTC')[f'retorno_{w}d'].transform('median')
    return df

def calcular_fluxo(df):
    df['fluxo'] = df['CAPTC_DIA'] - df['RESG_DIA']
    df['pl_lag1'] = df.groupby('CNPJ_FUNDO_CLASSE')['VL_PATRIM_LIQ'].shift(1)
    df['fluxo_pct'] = df['fluxo'].shift(1) / df['pl_lag1'].replace(0, np.nan)
    df['fluxo_pct_rank'] = df.groupby('DT_COMPTC')['fluxo_pct'].rank(pct=True)
    df['fluxo_21d'] = df.groupby('CNPJ_FUNDO_CLASSE')['fluxo'].transform(lambda x: x.shift(1).rolling(21).sum())
    df['fluxo_63d'] = df.groupby('CNPJ_FUNDO_CLASSE')['fluxo'].transform(lambda x: x.shift(1).rolling(63).sum())
    df['fluxo_21d_pct'] = df['fluxo_21d'] / df['pl_lag1']
    df['fluxo_63d_pct'] = df['fluxo_63d'] / df['pl_lag1']
    df['fluxo_acc_21_63'] = df['fluxo_21d'] - df['fluxo_63d']
    df['fluxo_streak_positivo'] = df.groupby('CNPJ_FUNDO_CLASSE')['fluxo'].transform(lambda x: (x.shift(1) > 0).rolling(10).sum())
    df['vol_fluxo_21d'] = df.groupby('CNPJ_FUNDO_CLASSE')['fluxo'].transform(lambda x: x.shift(1).rolling(21).std())
    return df

def calcular_risco(df):
    df['retorno'] = df.groupby('CNPJ_FUNDO_CLASSE')['VL_QUOTA'].pct_change().shift(1)
    df['vol_21d'] = df.groupby('CNPJ_FUNDO_CLASSE')['retorno'].transform(lambda x: x.rolling(21).std())
    df['vol_63d'] = df.groupby('CNPJ_FUNDO_CLASSE')['retorno'].transform(lambda x: x.rolling(63).std())
    df['z_retorno_21d'] = df.groupby('CNPJ_FUNDO_CLASSE')['retorno'].transform(lambda x: z_score(x, 21))
    return df

# ================================
# --- FUNÇÕES DE TREINAMENTO / THRESHOLD ---
# ================================

def ajustar_threshold(y_true, y_prob):
    melhor_t, melhor_score = 0.5, 0
    for t in np.arange(0.3, 0.7, 0.01):
        pred = (y_prob >= t).astype(int)
        recall = (pred & y_true).sum() / y_true.sum()
        if recall > melhor_score:
            melhor_t, melhor_score = t, recall
    return melhor_t

def treinar_com_validacao(modelo, x, y):
    split = int(len(x) * 0.8)
    x_tr, x_val = x.iloc[:split], x.iloc[split:]
    y_tr, y_val = y.iloc[:split], y.iloc[split:]
    modelo.fit(x_tr, y_tr, eval_set=[(x_val, y_val)], verbose=False)
    prob = modelo.predict_proba(x_val)[:,1]
    t = ajustar_threshold(y_val, prob)
    return modelo, t

# ================================
# --- EXECUÇÃO PRINCIPAL ---
# ================================

# --- Escolha inicial ---
print("Escolha uma opção:")
print("1 - Consolidar e filtrar arquivos")
print("2 - Apenas executar pipeline com arquivos existentes")
opcao = input("Digite 1 ou 2 (ou qualquer outra tecla para sair): ").strip()

if opcao == "1":
    print("Consolidando arquivos...")
    df = consolidar_csvs()
    print("Filtrando fundos de ações abertos...")
    df_filtrado = filtrar_fundos_acoes_abertos(df)
elif opcao == "2":
    print("Executando pipeline com arquivos existentes...")
else:
    print("Opção inválida. Encerrando programa.")
    exit()

# --- Leitura e preparação ---
print("Lendo arquivo inf_diario da classe de ações...")
df = pd.read_csv('inf_diario_acoes.csv', sep=';', encoding='latin1')
df['DT_COMPTC'] = pd.to_datetime(df['DT_COMPTC'])
df = df.sort_values(['CNPJ_FUNDO_CLASSE', 'DT_COMPTC'])

# --- Feature engineering ---
print("Calculando features...")
df = calcular_retornos(df)
df = calcular_fluxo(df)
df = calcular_risco(df)
df['dias_idade'] = (df['DT_COMPTC'] - df.groupby('CNPJ_FUNDO_CLASSE')['DT_COMPTC'].transform('min')).dt.days
df['log_pl'] = np.log(df['VL_PATRIM_LIQ'].where(df['VL_PATRIM_LIQ'] > 0))

# --- Features sazonais / calendário ---
df['dia_semana'] = df['DT_COMPTC'].dt.weekday
df['inicio_mes'] = df['DT_COMPTC'].dt.is_month_start.astype(int)
df['fim_mes'] = df['DT_COMPTC'].dt.is_month_end.astype(int)
df['mes'] = df['DT_COMPTC'].dt.month
df['trimestre'] = df['DT_COMPTC'].dt.quarter

# --- TARGET ---
df['fluxo_futuro_21d'] = df.groupby('CNPJ_FUNDO_CLASSE')['fluxo'].transform(
    lambda x: x.shift(-1).rolling(21, min_periods=21).sum()
)
df['target'] = (df['fluxo_futuro_21d'] >= df.groupby('DT_COMPTC')['fluxo_futuro_21d'].transform('quantile', 0.9)).astype(int)
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# --- Dataset para modelo ---
features = [
    'dias_idade', 'log_pl', 'NR_COTST',
    'retorno_21d', 'retorno_63d', 'retorno_21d_rel', 'retorno_63d_rel',
    'fluxo_pct', 'fluxo_pct_rank', 'fluxo_21d_pct', 'fluxo_63d_pct', 'fluxo_acc_21_63', 'fluxo_streak_positivo', 'vol_fluxo_21d',
    'vol_21d', 'vol_63d', 'dia_semana', 'inicio_mes', 'fim_mes',
    'mes', 'trimestre',
]

df_modelo = df[features + ['target', 'DT_COMPTC']].dropna().sort_values('DT_COMPTC').reset_index(drop=True)

# --- Holdout ---
print("Criando holdout...")
limite = df_modelo['DT_COMPTC'].quantile(0.75)
treino_df = df_modelo[df_modelo['DT_COMPTC'] <= limite]
teste_df  = df_modelo[df_modelo['DT_COMPTC'] > limite]

x_treino, y_treino = treino_df[features], treino_df['target']
x_teste, y_teste = teste_df[features], teste_df['target']

# --- Treinamento XGBoost ---
print("\nTreinando XGBoost...")
modelo_xgb = XGBClassifier(
    n_estimators=800,
    learning_rate=0.05,
    scale_pos_weight=(y_treino==0).sum()/(y_treino==1).sum(),
    eval_metric='logloss',
    random_state=0
)
modelo_xgb, threshold = treinar_com_validacao(modelo_xgb, x_treino, y_treino)

# Previsão
probabilidades = modelo_xgb.predict_proba(x_teste)[:,1]
predicoes = (probabilidades >= threshold).astype(int)

# ================================
# --- SHAP ---
# ================================
print("Calculando SHAP...")
x_amostra = x_teste.iloc[:5000]
x_amostra_1 = x_amostra[y_teste.loc[x_amostra.index] == 1]

explainer = shap.TreeExplainer(modelo_xgb, feature_perturbation="tree_path_dependent")
shap_values_1 = explainer(x_amostra_1)
shap_array_1 = shap_values_1.values if hasattr(shap_values_1, 'values') else shap_values_1

shap_importancia_1 = np.abs(shap_array_1).mean(axis=0)
shap_direcao_1 = shap_array_1.mean(axis=0)

ranking_features_1 = pd.DataFrame({
    'feature': x_amostra_1.columns,
    'importancia': shap_importancia_1,
    'direcao': shap_direcao_1
}).sort_values('importancia', ascending=False).reset_index(drop=True)

top10_1 = ranking_features_1.head(10)
plt.figure(figsize=(8,5))
cores = ['green' if d>0 else 'red' for d in top10_1['direcao']]
plt.barh(top10_1['feature'], top10_1['importancia'], color=cores)
plt.xlabel("Importância média SHAP")
plt.title("Top 10 features (classe 1)")
plt.gca().invert_yaxis()
plt.show()

print("\nTop features (SHAP - apenas classe 1):")
for i, row in top10_1.iterrows():
    simbolo_dir = '+' if row['direcao'] > 0 else '-'
    print(f"{i+1}. {row['feature']}: impacto {row['importancia']:.3f}, direção {simbolo_dir}")

# --- Métricas ---
print("\n--- XGBoost ---")
print("Threshold:", threshold)
print("Acurácia:", accuracy_score(y_teste, predicoes))
print(classification_report(y_teste, predicoes))
print("ROC-AUC:", roc_auc_score(y_teste, probabilidades))

# ================================
# --- Walk-forward ---
# ================================
print("\nExecutando walk-forward...")

def precision_at_k(y_true, y_prob, k=0.1):
    n = int(len(y_prob) * k)
    idx = np.argsort(y_prob)[-n:]
    return y_true.iloc[idx].mean()

def lift_at_k(y_true, y_prob, k=0.1):
    prec = precision_at_k(y_true, y_prob, k)
    base = y_true.mean()
    return prec / base

tscv = TimeSeriesSplit(n_splits=5)
aucs, pr_aucs, precision_k_list, lift_k_list = [], [], [], []

for i, (tr_idx, te_idx) in enumerate(tscv.split(df_modelo)):
    treino_fold, teste_fold = df_modelo.iloc[tr_idx], df_modelo.iloc[te_idx]
    x_tr, y_tr = treino_fold[features], treino_fold['target']
    x_te, y_te = teste_fold[features], teste_fold['target']

    modelo = XGBClassifier(
        n_estimators=800,
        learning_rate=0.05,
        scale_pos_weight=(y_tr==0).sum()/(y_tr==1).sum(),
        eval_metric='logloss',
        random_state=0
    )
    modelo, t = treinar_com_validacao(modelo, x_tr, y_tr)
    prob = modelo.predict_proba(x_te)[:,1]
    pred = (prob >= t).astype(int)

    aucs.append(roc_auc_score(y_te, prob))
    pr_aucs.append(calcular_pr_auc(y_te, prob))

    print(f"Fold {i+1}: ROC-AUC={aucs[-1]:.4f}, PR-AUC={pr_aucs[-1]:.4f}, threshold={t:.2f}")

    prec_k = precision_at_k(y_te, prob, k=0.1)
    lift_k = lift_at_k(y_te, prob, k=0.1)
    precision_k_list.append(prec_k)
    lift_k_list.append(lift_k)

    print(f"Precision@10%: {prec_k:.3f}, Lift: {lift_k:.2f}\n")

# --- Visualização walk-forward ---
folds = list(range(1, len(precision_k_list)+1))
media_precision = np.mean(precision_k_list)

plt.figure(figsize=(8,5))
plt.bar(folds, precision_k_list, color='skyblue', label='Precision@10% por fold')
plt.axhline(media_precision, color='red', linestyle='--', linewidth=2, label=f'Média = {media_precision:.3f}')
plt.xticks(folds)
plt.ylim(0, 1)
plt.xlabel("Fold")
plt.ylabel("Precision@10%")
plt.title("Precision@10% por Fold (Walk-Forward)")
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

print("Média ROC-AUC walk-forward:", np.mean(aucs))
print("Média PR-AUC walk-forward:", np.mean(pr_aucs))