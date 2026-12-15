# Atividade 1 — GPT-2 em português: Vanilla × RMSNorm

## Reprodução
1. Abra este notebook no Kaggle e anexe o Dataset do corpus em Add Input.
2. Em Settings, selecione uma GPU (T4, se disponível).
3. Ative EXECUTAR_TREINO se necessário e execute as células em ordem. O notebook treina o tokenizador próprio,
   prepara os dados, treina Vanilla e RMSNorm e gera logs, gráficos e checkpoints.
4. O teste final não é executado antes da liberação oficial pelo professor.

## Organização
- `checkpoints/`: checkpoints intermediários e finais (.pt).
- `logs/`: logs CSV e resumos JSON dos treinamentos.
- `cache/`: tokens pré-processados (.npy) e tokenizador próprio.
- `resultados/`: gráficos, amostras e avaliações na validação.
- `codigo/evaluate.py`: script para calcular BPB.
- `entrega/`: cópias dos arquivos finais e este README.

## Hashes SHA-256 dos checkpoints finais
- `vanilla_final.pt`: `2205b2ecf3b495a7ac321ad5ccc302184851c43913482afee75b78b37fce5bce`
- `rmsnorm_final.pt`: `05a9eabda9e2237335a4cf7211a249a6d5f27d16ee2fcf0a4201210c8a83fa2f`

## Avaliação no conjunto de teste
O conjunto de teste será avaliado somente após sua liberação pelo professor.
Use `evaluate.py` com o checkpoint registrado e o tokenizador próprio.
Não regrave os checkpoints após registrar os hashes.
