# TI0175 – Inteligência Computacional Aplicada

O projeto aborda a aplicação e comparação de métodos de classificação linear e não linear em um conjunto de dados de solicitações de financiamento, buscando distinguir candidaturas bem-sucedidas (*Successful*) das malsucedidas (*Unsuccessful*).

## Dados e análises

O conjunto de dados possui **8.708 observações**, das quais **8.190 são utilizadas para treinamento** e **518 para teste**. Após a seleção dos atributos, foram considerados **252 preditores** e duas classes de saída: *Successful* e *Unsuccessful*.

O trabalho inclui:

- Pré-processamento dos dados e padronização dos preditores;
- Análise da distribuição das classes;
- Implementação e avaliação da Análise Discriminante Linear (LDA);
- Implementação e avaliação da Análise Discriminante Quadrática (QDA);
- Implementação e avaliação do método dos K-Vizinhos Mais Próximos (KNN);
- Comparação entre métodos de classificação lineares e não lineares;
- Avaliação dos modelos por meio de métricas como acurácia, matriz de confusão, precisão, recall, F1-score e Brier Score;

## Como executar

**Requisitos:** Python 3.9 ou superior e as bibliotecas:

- `pandas`
- `numpy`
- `scikit-learn`
- `matplotlib`
- `seaborn`

Instale as dependências com:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

Os scripts devem ser executados a partir do diretório principal do projeto, mantendo a estrutura de pastas utilizada para armazenar os dados pré-processados.


## Arquivos principais

- `pre-processing.py`: realização do pré-processamento e padronização dos dados.
- `[arquivo_lda.py]`: implementação e avaliação do modelo LDA.
- `[arquivo_qda.py]`: implementação e avaliação do modelo QDA.
- `[arquivo_knn.py]`: implementação e avaliação do modelo KNN.
- `PreProcData/`: diretório contendo os conjuntos de treinamento e teste pré-processados.

## Contribuições dos autores

| **Autor** | **Contribuição** |
|---|---|
| André | KNN e partes referentes |
| Lorena | QDA e partes referentes |
| Thaís | LDA e partes referentes |

## Uso de inteligência artificial

A IA foi utilizada durante o projeto a fim de facilitar a organização do documento e para formatação correta do overleaf, mostrando-se extremamente útil para o preenchimento de tabelas com os dados apurados pelo código e para ajudar a manter o formato IEEE. Além disso, foi utilizada para criar este README de maneira organizada.
