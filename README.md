# Atividade 1 — GPT-2 em português: Vanilla × RMSNorm

## 1. Objetivo

Este projeto implementa e compara duas arquiteturas GPT-2 treinadas sobre textos acadêmicos em português: o modelo Vanilla, com LayerNorm, e uma variante com RMSNorm.

Ambos os modelos utilizam o mesmo tokenizador próprio Byte-Level BPE, com vocabulário de 16.000 tokens, e seguem o mesmo protocolo experimental, permitindo comparar qualidade preditiva e eficiência computacional.

## 2. Reprodução dos experimentos no Kaggle

Para reproduzir os treinamentos do zero:

1. Abra o notebook no Kaggle.
2. Em **Add Input**, anexe o Dataset do corpus e os demais arquivos necessários.
3. Em **Settings**, selecione uma GPU, preferencialmente Tesla T4, se disponível.
4. Configure a variável `EXECUTAR_TREINO` conforme necessário.
5. Execute as células do notebook em ordem.

O notebook realiza a preparação dos dados, o treinamento do tokenizador próprio, a pré-tokenização, o treinamento dos modelos Vanilla e RMSNorm e a geração de logs, gráficos, amostras e checkpoints.

**Importante:** a reprodução completa envolve treinamento. Não é necessário executar novamente essa etapa para calcular o BPB no conjunto de teste, desde que os checkpoints finais já estejam disponíveis.

## 3. Organização dos arquivos

Os arquivos gerados durante a execução são organizados da seguinte forma:

```text
projetoLLM/
│
├── checkpoints/
│   ├── vanilla_final.pt
│   └── rmsnorm_final.pt
│
├── logs/
│   ├── vanilla_log.csv
│   ├── rmsnorm_log.csv
│   ├── vanilla_protocolo.json
│   └── rmsnorm_protocolo.json
│
├── cache/
│   ├── meu_tokenizador_16k.json
│   ├── train_ids.npy
│   └── val_ids.npy
│
├── resultados/
│   ├── vanilla_amostras.csv
│   ├── rmsnorm_amostras.csv
│   ├── distinct2_comparacao.csv
│   ├── vanilla_eval_val.json
│   ├── rmsnorm_eval_val.json
│   └── graficos/
│
├── src/
│   └── evaluate.py
│
└── entrega/
    └── README.md
```

No Kaggle, os arquivos gerados ficam inicialmente em `/kaggle/working/projetoLLM`. Para preservá-los entre sessões, publique ou atualize um Dataset com os artefatos necessários.

## 4. Tokenizador

Foi desenvolvido um tokenizador próprio Byte-Level BPE com vocabulário de 16.000 tokens, treinado exclusivamente com o conjunto de treinamento.

O mesmo tokenizador foi utilizado na pré-tokenização dos dados e nos treinamentos Vanilla e RMSNorm.

O tokenizador de referência do corpus foi utilizado para comparação de fertilidade e segmentação, não para treinar os modelos comparativos.

Para reproduzir a avaliação, deve ser utilizado exatamente o tokenizador correspondente aos checkpoints.

## 5. Hashes SHA-256 dos checkpoints finais

Os hashes abaixo identificam os pesos finais utilizados nos experimentos:

| Checkpoint | SHA-256 |
|---|---|
| `vanilla_final.pt` | `2205b2ecf3b495a7ac321ad5ccc302184851c43913482afee75b78b37fce5bce` |
| `rmsnorm_final.pt` | `05a9eabda9e2237335a4cf7211a249a6d5f27d16ee2fcf0a4201210c8a83fa2f` |

**Importante:** não regrave, sobrescreva ou retreine esses checkpoints após o registro dos hashes. A integridade dos arquivos deve ser conferida antes da avaliação final.

## 6. Como executar o evaluate.py

O script `evaluate.py` permite avaliar um checkpoint já treinado, sem realizar novo treinamento.

### 6.1. Execução local (Windows)

Na raiz do projeto, abra o terminal e execute:

**Avaliação do Vanilla:**

```bash
python src/evaluate.py --modelo vanilla --checkpoint checkpoints/vanilla_final.pt --texto dados/val.txt --tokenizer tokenizer/meu_tokenizer_16k.json --saida resultados/check_vanilla_val.json
```

**Avaliação do RMSNorm:**

```bash
python src/evaluate.py --modelo rmsnorm --checkpoint checkpoints/rmsnorm_final.pt --texto dados/val.txt --tokenizer tokenizer/meu_tokenizer_16k.json --saida resultados/check_rmsnorm_val.json
```

Para avaliar o conjunto de teste, substitua `dados/val.txt` pelo caminho do arquivo de teste.

Por exemplo:

```bash
python src/evaluate.py --modelo vanilla --checkpoint checkpoints/vanilla_final.pt --texto dados/test.txt --tokenizer tokenizer/meu_tokenizer_16k.json --saida resultados/check_vanilla_teste.json
```

```bash
python src/evaluate.py --modelo rmsnorm --checkpoint checkpoints/rmsnorm_final.pt --texto dados/test.txt --tokenizer tokenizer/meu_tokenizer_16k.json --saida resultados/check_rmsnorm_teste.json
```

Os comandos pressupõem que os arquivos e dependências estejam disponíveis nos caminhos indicados.

### 6.2. Execução no Kaggle

No Kaggle, os caminhos devem apontar para os arquivos disponíveis em `/kaggle/input` e os resultados devem ser salvos em `/kaggle/working`.

A avaliação pode ser realizada pela célula específica do notebook, que utiliza a função `rodar_evaluate()` para executar o script nos dois checkpoints.

### 6.3. Conferência dos resultados

Após a execução, os resultados são salvos em formato JSON na pasta `resultados/`.

Na avaliação final, devem ser conferidos os hashes SHA-256 dos checkpoints para garantir que os pesos utilizados são os mesmos registrados neste README.

**Importante:** a execução do `evaluate.py` não atualiza os pesos do modelo e não exige novo treinamento.

## 7. Avaliação no conjunto de teste

O conjunto de teste deverá ser avaliado somente após sua liberação oficial pelo professor.

Essa etapa pode ser realizada sem executar novamente os treinamentos, utilizando:

- Os checkpoints finais Vanilla e RMSNorm.
- O tokenizador próprio BPE de 16k utilizado nos treinamentos.
- O script `src/evaluate.py`.
- O arquivo de teste disponibilizado pelo professor.

Procedimento:

1. Anexe o Dataset que contém o arquivo de teste ao notebook no Kaggle.
2. Informe o caminho completo do arquivo na variável `ARQUIVO_TESTE`.
3. Execute a célula de avaliação do BPB no teste.
4. O script avaliará os dois checkpoints e conferirá seus hashes SHA-256.
5. Os resultados serão salvos em `teste_bpb.json`.

A avaliação somente será considerada válida se os hashes dos checkpoints corresponderem aos valores registrados neste README.

**Não é necessário executar novamente o treinamento para calcular o BPB de teste.** A avaliação deve utilizar os pesos já registrados, sem atualização dos parâmetros.

## 8. Arquivos importantes para a entrega

- Notebook completo utilizado nos experimentos.
- Checkpoint final do Vanilla.
- Checkpoint final do RMSNorm.
- Tokenizador próprio BPE de 16k.
- Logs e protocolos dos treinamentos.
- Resultados das avaliações na validação.
- Comparações de geração e distinct-2.
- Relatório final.
- Resultado do BPB no teste, após a liberação oficial.

## 9. Observações de reprodutibilidade e limitações

Os modelos foram treinados com o mesmo tokenizador, corpus, configuração arquitetural de base e orçamento de tokens. A única modificação arquitetural da comparação foi a substituição da LayerNorm pela RMSNorm.

Foi realizada uma execução por arquitetura. Portanto, as diferenças observadas devem ser interpretadas como resultados experimentais preliminares, sem generalização estatística.

O conjunto de teste não deve ser utilizado no treinamento nem na construção do tokenizador. Sua utilização é reservada à avaliação final.