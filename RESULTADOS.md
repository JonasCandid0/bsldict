# Resultados — Reprodução de Momeni et al. (2021) / Varol et al. (2022), Etapa 2

| Versão | O que é | Situação | Decisão |
|---|---|---|---|
| V1 | Demo dos autores + comparação I3D × MediaPipe × mãos em Libras | Em andamento | — |
| V2 | Pós-processamento de Rastgoo et al. (2024) (código em reproducao-comum) | Em andamento | — |

## V1 — andamento

### Parte 1: demo dos autores (concluída em 12/12/2026)
- Código: fork de gulvarol/bsldict, commit base 8629693.
- Ambiente: micromamba `bsldict`, Python 3.11.18, torch 2.11.0+cu128, OpenCV 5.1.0, matplotlib 3.11 (autores: Python 3.8, torch 1.7.0, OpenCV 4.5).
- Porte (commit 9f5ba4b):
  - demo.py:137: `.squeeze(2)` triplo → `.flatten(1)` (a saída do I3D+MLP já é [lote, 256]);
  - utils.py, fig2data: `tostring_rgb()` (removido no matplotlib novo) → `buffer_rgba()`.
- Pesos: i3d_mlp.pth.tar (59 MB) e bsldict_v1.pkl (147 MB), baixados dos scripts dos autores; fora do git.
- Resultado: sinal "apple" encontrado no quadro 116 de 174, similaridade 0,94 (limiar dos autores: 0,7). Curva visualmente igual à de demo/sample_data/output_apple.gif.
- Saída: resultados/etapa2_v1/demo_apple.mp4 e .gif.
- Observação: as opções --viz_with_dict, --gen_gif e --slide_materials usam type=bool, então "0" não desliga nada (defeito do código original, sem efeito na detecção).

### Falta
- Medir o tempo do HaMeR por quadro e decidir o braço (c).
- Instalar e testar o MediaPipe.
- Amostra de Libras (V-LIBRASIL fora do ar em 12/12; alternativa: MINDS-Libras).
- Extrair as três representações, comparar num sinalizante não visto.
- Histograma de confiança do I3D em Libras (para o limiar do artigo 5).