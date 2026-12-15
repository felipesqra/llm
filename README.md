# GPT-2 do zero em português — Atividade 1, pós-graduação

O repositório reproduz o benchmark de otimizações, os quatro treinos e a análise dos modelos. A configuração está em [configs/pos.json](configs/pos.json). Os quatro modelos usam o tokenizador BPE de 16 mil entradas, semente 123, contexto de 256 tokens e o mesmo orçamento de treino. Cada treino registra 837 passos e 27.426.816 tokens.

## Reproduzir os experimentos

Use Python 3.10 ou superior, PyTorch com CUDA e uma GPU para o benchmark e os treinos. O corpus extraído deve estar na pasta `corpus_ufcg_introducoes_alunos (Unzipped Files)` na raiz do projeto. Instale as dependências e execute a partir da raiz.

```bash
python3 -m pip install -r requirements.txt
python3 evaluate.py run --run-dir runs/reproducao_nova
```

O comando prepara os dados, executa o benchmark e os quatro treinos, gera as análises e registra o manifesto da nova execução. Use uma pasta de saída inédita para começar do zero ou repita o mesmo caminho para retomar uma execução interrompida.

Para executar as etapas separadamente, use a mesma pasta de saída em todos os comandos.

```bash
EXECUCAO=runs/reproducao_nova
python3 evaluate.py run --run-dir "$EXECUCAO" --stage benchmark
python3 evaluate.py run --run-dir "$EXECUCAO" --stage train --experiment vanilla
python3 evaluate.py run --run-dir "$EXECUCAO" --stage train --experiment moe_active
python3 evaluate.py run --run-dir "$EXECUCAO" --stage train --experiment moe_total
python3 evaluate.py run --run-dir "$EXECUCAO" --stage train --experiment rmsnorm_swiglu
python3 evaluate.py run --run-dir "$EXECUCAO" --stage analyze
python3 evaluate.py run --run-dir "$EXECUCAO" --stage freeze
```

## Reproduzir no Colab com Drive

1. Coloque a pasta do projeto no Drive e abra [GPT2_reproducao_completa.ipynb](notebooks/GPT2_reproducao_completa.ipynb) no Colab com GPU.
2. Confira `PASTA_PROJETO` na célula de configuração. Defina `NOME_EXECUCAO = "reproducao_nova"` e mantenha `ARQUIVO_TESTE` vazio.
3. Selecione **Executar tudo**. Para retomar a sessão, use novamente o mesmo nome de execução.

## Resultados e checkpoints da entrega

Os resultados do artigo vêm da execução em `runs/reproducao/`. Os [logs de treino e benchmark](runs/reproducao/checkpoints/), as [métricas de validação](runs/reproducao/analysis/metrics/validation_evaluation.csv) e os [gráficos](runs/reproducao/analysis/figures/) estão nessa pasta.

Os SHA-256 abaixo são os do [manifesto dos checkpoints da entrega](runs/reproducao/checkpoint_manifest.json).

| Modelo | Checkpoint em `runs/reproducao/checkpoints/` | SHA-256 |
|---|---|---|
| Vanilla | `checkpoint_vanilla_optimized.pt` | `8060730e7ad460c9532a02ff89464fd647ecb011f1dd623a73bbbb38b9b6d074` |
| MoE ativo | `moe_active.pt` | `dc1f26c01caaacb7956a23ad14244624d5cfb9c0d52bf3a190abe82c69817af8` |
| MoE total | `moe_total.pt` | `ef06980c69a23793d6a8dfd39f0d3adfc7b8972a60f8df1dde99410369b41bce` |
| RMSNorm + SwiGLU | `checkpoint_rmsnorm_swiglu.pt` | `5eebbe3475556d70ff2b78e4223fa313e1966be4d5e7ee53dc140d724b706852` |

## Baixar os pesos da entrega

Os quatro arquivos `.pt` da tabela estão no Google Drive. Baixe os pesos na [pasta do Google Drive](https://drive.google.com/drive/folders/1bxdIZmChUegOnIPWz1tRbH6SxUtPjNgE?usp=sharing) e coloque os quatro arquivos em `runs/reproducao/checkpoints/`, preservando os nomes da tabela. O manifesto e os logs ficam no repositório.

## Avaliar um arquivo de texto

Quando o professor disponibilizar o arquivo de teste em UTF-8, execute o comando a partir da raiz do projeto. Substitua o caminho indicado pelo caminho do arquivo recebido.

```bash
DADOS="corpus_ufcg_introducoes_alunos (Unzipped Files)"
ENTREGA=runs/reproducao

python3 evaluate.py \
  --checkpoint "$ENTREGA/checkpoints/moe_active.pt" \
  --text "/caminho/do/arquivo.txt" \
  --tokenizer "$DADOS/tokenizer_16k/tokenizer.json" \
  --manifest "$ENTREGA/checkpoint_manifest.json"
```

O comando confere os hashes do checkpoint e do tokenizador, lê o texto e imprime o resultado em JSON, incluindo o campo `bpb`. Repita com os demais checkpoints da tabela para avaliar cada modelo. Para conferir o exemplo antes da liberação, use `"$DADOS/val.txt"` como valor de `--text`. Para o MoE ativo, o BPB esperado na validação é aproximadamente 1,5634.

## Notebooks de desenvolvimento

- [Vanilla e benchmark](notebooks/GPT2_llm_vanilla_optimized.ipynb)
- [Duas variantes MoE](notebooks/GPT2_llm_moe.ipynb)
- [RMSNorm e SwiGLU](notebooks/GPT2_llm_rmsnorm_swiglu_clean.ipynb)
- [Análise dos quatro modelos](notebooks/GPT2_llm_final_analysis.ipynb)
