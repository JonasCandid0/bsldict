# Resultados — Reprodução de Momeni et al. (2021) / Varol et al. (2022), Etapa 2

| Versão | O que é | Situação | Decisão |
|---|---|---|---|
| V1 | Demo dos autores + comparação I3D × MediaPipe × mãos em Libras | Concluída em 13/12/2026 | MediaPipe + HaMeR é a melhor representação (LR 0,973); I3D levar para poucos exemplos; MediaPipe adaptar (complemento); HaMeR levar |
| V2 | Pós-processamento de Rastgoo et al. (2024) (código em reproducao-comum) | Concluída em 13/12/2026 | Adaptar: com o limiar 0,51 os sinais não saem separados no MINDS (WER 96%, mF1S 32 contra 71 da divisão uniforme); a função segue como decodificador sobre um modelo de fronteiras (Etapa 3 V2) e com limiar ajustado na validação (Etapa 4) |
| V3 | I3D × MediaPipe × HaMeR repetida no V-LIBRASIL (1.364 sinais, intérprete não visto; código em reproducao-comum) | Concluída em 17/12/2026 | I3D sai da entrada e o fine-tuning do I3D é descartado: MediaPipe + HaMeR vence em 9 de 9 comparações (RL 0,117 contra 0,061; McNemar p = 4,3e-23); levar MediaPipe + HaMeR para a Fase B |
| V4 | Rosto e olhar (MediaPipe face mesh) somados a MediaPipe + HaMeR no V-LIBRASIL, intérprete não visto (código em reproducao-comum) | Concluída em 18/12/2026 | Adaptar: rosto + olhar piora a identificação de sinais isolados (LR 0,108 contra 0,117; McNemar p = 0,021); entram na Fase B só como ablação no CCD-TAAL |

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

### Parte 2: extração MediaPipe, braço (b) (concluída em 12/12/2026)
- Código: reproducao-comum, commit 48f2b0d (reproducao_comum/extracao/mediapipe_holistic.py).
- Ambiente: micromamba `mediapipe` (Python 3.11, MediaPipe 1.4.0, opencv-contrib-python-headless, libegl/libgles/libglvnd do conda-forge). Rodar com LD_LIBRARY_PATH=$CONDA_PREFIX/lib.
- Modelo: holistic_landmarker.task (13 MB, float16, Hugging Face litert-community), em ~/dados/modelos.
- Diferença em relação a Moryossef et al. 2023: MediaPipe 1.4.0 não tem mais o Holistic legado; usado o HolisticLandmarker (Tasks). Mesmos 75 pontos (33 corpo + 21 + 21 mãos); face fora por padrão.
- Teste no vídeo da demo (BSL, 174 quadros, 256x256, 25 qps): 12,6 ms/quadro na CPU (79,6 qps, 3,2x o tempo real); corpo 100%, mão esq. 100%, mão dir. 96% dos quadros.
- Pendente: o log avisa "NORM_RECT without IMAGE_DIMENSIONS is only supported for the square ROI". O vídeo de teste é quadrado; conferir as coordenadas em vídeo retangular (Libras) desenhando os pontos antes de extrair o corpus. Resolvido em 13/12: no vídeo 1080p do MINDS, os pontos das mãos do MediaPipe caem sobre as mãos (ver "Parte 3").


### Parte 3: features de mão do HaMeR, braço (c) (pré-teste concluído em 13/12/2026)
- Método: script de extração dos autores de Low et al. (2025), `data_prep/Extract_HaMeR_Single.py` (repositório Hands-On), reproduzido em `reproducao-comum` (commit c2eddea, `reproducao_comum/extracao/hamer_lowetal.py`). O ViTPose+ Huge acha as mãos (mais de 3 pontos com confiança > 0,5); recorte ampliado 2,0x; o HaMeR devolve a pose (2×15×3×3) e a orientação global (2×3×3): 288 features por quadro. Uma mão só: duplicada; nenhuma: zeros.
- Fora da Base de Conhecimento: Low et al. (2025) e HaMeR (Pavlakos et al., 2024).
- DECISÃO PRÓPRIA: pessoa = quadro inteiro (opção `--bbox False` do script dos autores), sem o detector de pessoa ViTDet (detectron2).
- Ambiente `hamer`: Python 3.10, PyTorch 2.11.0+cu128, numpy 1.23.5, mmcv 1.3.9. Receita e ajustes em `reproducao-comum/ambientes/hamer_LEIAME.md`. Uma linha do ViTPose foi corrigida (forçava OSMesa). Modelo carregado com `init_renderer=False` (o driver do servidor não tem EGL).
- Tempo (vídeo da demo, 174 quadros de 256×256, 1 GPU RTX PRO 6000, mediana sem os 5 primeiros quadros): ViTPose 32,6 + HaMeR 27,0 = 59,6 ms/quadro (16,8 quadros/s). Carga dos modelos: 8,9 s.
- Detecção: as duas mãos em 100% dos quadros.
- Verificação (DECISÃO PRÓPRIA): distância entre os 21 pontos da mão do HaMeR, projetados na imagem, e os de referência. HaMeR × ViTPose: mediana 3,4 px (6,9% da diagonal da mão), p90 5,1 px (11,1%). HaMeR × MediaPipe (referência independente): mediana 2,3 px (4,7%), p90 3,8 px (8,5%). Conferência visual em `input_hamer_q0138.jpg`: pontos das três fontes sobre as mãos.
- Decisão do pré-teste: braço (c) = HaMeR (viável). Ressalva: medir de novo em vídeo 1080p (MINDS), porque o código dos autores borra a imagem inteira para cada mão.
- Teste em 1080p (MINDS-Libras, `01AcontecerSinalizador01-1.mp4`, 104 quadros de 1920×1080, 13/12/2026). Com a pessoa = quadro inteiro, os pontos do ViTPose ficam quantizados numa grade de ~30 px (o ViTPose reduz a pessoa a 256×192): HaMeR × ViTPose, mediana 19,4% da diagonal; HaMeR × MediaPipe, mediana 5,8%, p90 45,9%.
- DECISÃO PRÓPRIA (opção `--pessoa mediapipe`, commit ce7e9f3): retângulo fixo da pessoa por vídeo = união dos pontos do corpo do MediaPipe com visibilidade ≥ 0,5 no vídeo todo, com margens de 10% nos lados, 25% em cima e 5% embaixo. Substitui o detector de pessoa ViTDet do script dos autores. No mesmo vídeo: HaMeR × ViTPose, mediana 7,0% (p90 19,9%); HaMeR × MediaPipe, mediana 4,8% (p90 13,5%), no nível do vídeo da demo.
- Tempo em 1080p: ViTPose 33,3 + HaMeR 35,1 = 68,4 ms/quadro. MINDS completo (~165 mil quadros) ≈ 3 h em 1 GPU.
- Detecção em 1080p: mãos em 59% (esq.) e 65% (dir.) dos quadros. Nos 34,6% sem mão, as mãos estão abaixadas e fora da imagem (início e fim do vídeo), conferido nas imagens. O MediaPipe tem taxas parecidas (54% e 58%).
- Decisão: extrair o MINDS com `--pessoa mediapipe`. O braço (c) passa a depender do MediaPipe (braço b) para o retângulo da pessoa.

### Parte 4: I3D, braço (a), e extração do sinalizador 1 do MINDS (13/12/2026)
- Código: `reproducao-comum/reproducao_comum/extracao/i3d_bsldict.py` (commit 7a192ec). Modelo `i3d_mlp.pth.tar` dos autores (I3D treinado no BSL-1K + MLP do BSLDict). Pré-processamento da demo (`demo/utils.py`): 25 qps, 256×256 com recorte central de 224×224, cores −0,5, janelas de 16 quadros com passo 1. Saídas por janela: `embds_i3d` (1024, a feature do braço a), `embds_mlp` (256), confiança máxima do softmax (1064 classes do BSL-1K) e centro da janela em quadro do vídeo original.
- DECISÃO PRÓPRIA: reamostragem para 25 qps na memória (quadro original mais próximo de cada instante k/25 s), sem regravar o vídeo; a demo regrava o próprio arquivo com o ffmpeg.
- DECISÃO PRÓPRIA: recorte quadrado da pessoa (mesmo retângulo do MediaPipe do braço c) antes de redimensionar; a demo redimensiona o quadro inteiro, o que achataria o vídeo 1920×1080 em 1,78× na horizontal.
- Tempo: 2,8 ms por janela (1 GPU) e ~0,4 s de leitura por vídeo.
- Sinalizador 1 (100 vídeos, 13.781 quadros), extração em lote. MediaPipe: corpo 100%, mão esquerda 12,3%, mão direita 52,3%. HaMeR: 0 quadros com valores inválidos, 0 inconsistências entre "sem mão" e feature zerada, sem mão em 42,0% dos quadros, esquerda 12,9%, direita 57,9%. Os dois detectores concordam: a maioria dos 20 sinais usa só a mão dominante, e a outra fica em repouso fora da imagem.
- HaMeR: aviso de divisão por zero em `hamer/datasets/utils.py:25` (retângulo de mão com largura 0). A função calcula a largura a partir da altura; nenhum quadro saiu com valor inválido.
- Anotação para o artigo 5 (Momeni et al., 2022): confiança máxima do I3D em 9.853 janelas: mediana 0,044, p90 0,36, máxima 0,92; 4,3% das janelas ≥ 0,5 e 0,22% ≥ 0,8 (`reproducao-comum/resultados/etapa2_v1/Sinalizador01_i3d_confianca.png`). As predições do I3D treinado em BSL não servem como pseudo-rótulos em Libras; os limiares de 0,5 e 0,8 terão de ser calibrados num modelo treinado em Libras (Fase B).
- Arquivos: features em `~/dados/minds/features/{mediapipe,hamer,i3d}/Sinalizador01` (fora do git). Resumos em `reproducao-comum/resultados/etapa2_v1/`: `minds_hamer_Sinalizador01.csv`, `minds_i3d_Sinalizador01.csv`, `Sinalizador01_resumo.json` e o histograma.

### Parte 5: extração completa do MINDS-Libras (concluída em 13/12/2026)
- Sinalizadores 02 a 12 baixados do Zenodo (registro 2667329), md5 conferido, extraídos em modo fluxo; cada zip apagado depois da conferência. Total: 1158 vídeos (S03: 85, S04: 95, S07: 103, S09: 75, demais: 100). O S07 tem 3 repetições a mais (09Barulho-6 e -7, 14Filho-6).
- Script `reproducao-comum/scripts/etapa2_v1_extrair_minds.sh` (commit 76c440d): MediaPipe em 8 processos (9 min), HaMeR em 2 GPUs (13 a 21 min por sinalizador), I3D em 1 GPU (~1,5 min por sinalizador). Das 13h43 às 15h23.
- Integridade: 1158 vídeos nos três braços; HaMeR com 0 quadros não finitos e 0 inconsistências; pose detectada em 100% dos quadros de todos os sinalizadores.
- Confiança do I3D por sinalizador: mediana de 0,022 a 0,056; janelas ≥ 0,5 entre 0,9% e 4,3%. Confirma a anotação da Parte 4 para o artigo 5.
- Achado: o enquadramento muda entre sinalizadores e separa três grupos (comparação quadro a quadro HaMeR × MediaPipe):
  - Grupo i (03, 11, 12 e, em parte, 04): mãos em repouso dentro do quadro; os dois detectores as veem em ~100% dos 5 primeiros quadros e concordam (detecções só do HaMeR: 3% a 10%; 30% no S04).
  - Grupo ii (06, 07, 08, 10): mãos cortadas pela borda de baixo; 41% a 68% das detecções do HaMeR não têm mão do MediaPipe, com o punho a 96%–97% da altura e confiança do ViTPose de 0,56 a 0,67 (0,83 a 0,92 quando os dois concordam).
  - Grupo iii (01, 02, 05, 09): repouso fora do quadro; nenhum detector vê mão no repouso.

### Parte 6: comparação A, agregação no tempo (concluída em 13/12/2026)
- Código: `reproducao_comum/comparacao/representacoes.py` e `scripts/etapa2_v1_comparacao_A.py` (commits 745708b e 3d30ea4).
- Protocolo: 12 rodadas, cada uma com um sinalizador de teste não visto (como o SENT-TEST de Momeni et al. 2022 e a análise por sinalizador de Bull et al. 2021). Cada vídeo vira um vetor de média e desvio no tempo. (i) Regressão logística com padronização; C em {0,01; 0,1; 1; 10} por validação GroupKFold(4) nos sinalizadores de treino. (ii) Poucos exemplos: 1 e 5 vídeos por sinal, 10 sorteios, centróide por classe e cosseno. Métrica: acerto balanceado (top-1) e top-5. Comparação: Wilcoxon pareado nas 12 rodadas, com correção de Holm por método.
- Resultado (média ± desvio nas 12 rodadas):

| Braço | LR | top-5 | 1 exemplo | 5 exemplos |
|---|---|---|---|---|
| (a) I3D | 0,854 ± 0,068 | 0,995 | 0,510 | 0,727 |
| (b) MediaPipe | 0,777 ± 0,127 | 0,985 | 0,253 | 0,352 |
| (c) HaMeR | 0,930 ± 0,051 | 0,993 | 0,373 | 0,562 |
| MediaPipe + HaMeR | 0,973 ± 0,035 | 0,999 | 0,401 | 0,624 |

- Wilcoxon: com correção de Holm, todas as diferenças são significativas a 5%, exceto HaMeR × MediaPipe + HaMeR com 1 exemplo (p = 0,11; 8 rodadas a 4). Menor p possível com 12 rodadas: 0,00049.
- Sem as 3 repetições extras do S07: diferenças de no máximo 0,004 e mesma ordem dos braços (`comparacao_A_sem_extras`).
- Leitura: com treino completo, HaMeR é o melhor braço sozinho e a soma com o MediaPipe é a melhor; com poucos exemplos, o I3D é o melhor. Interpretação plausível, ainda não testada: o HaMeR codifica configuração e orientação da mão, mas não a locação; o MediaPipe traz locação e movimento em relação ao corpo.

### Parte 7: comparação B, LSTM de Rastgoo et al. 2024 (concluída em 13/12/2026)
- Código: `reproducao_comum/comparacao/temporal.py`, `lstm.py` e `scripts/etapa2_v1_comparacao_B.py`. Classificador do artigo (Seções 3.3 e 4.2, Tabela 2): LSTM many-to-one, FC e softmax; 50 quadros por vídeo; Adam, taxa 0,005 dividida por 10 a cada 10 épocas, lote 50, weight decay 1e-4, até 200 épocas com parada antecipada. Mesmo protocolo de 12 rodadas; validação no sinalizador seguinte (circular); 3 sementes por rodada.
- Versão fiel ao artigo: I3D 0,621 ± 0,123; MediaPipe 0,535 ± 0,101; HaMeR 0,682 ± 0,131; MediaPipe + HaMeR 0,712 ± 0,088 (melhor época média de 12 a 20).
- Diagnóstico pelo histórico dos 144 treinos: no I3D e no MediaPipe a perda de treino chega perto de zero (mediana da mínima 0,026 e 0,089) e a validação para: faltam dados (~50 vídeos por sinal, contra 100 no artigo). No HaMeR e no MediaPipe + HaMeR a perda para em 0,30 a 0,36 quando a taxa chega a 0,00005 (época ~21), com a validação ainda subindo: o cronograma da taxa trava o aprendizado.
- Variante passo 50 (a taxa cai a cada 50 épocas; o resto igual): I3D 0,632 ± 0,122; MediaPipe 0,569 ± 0,080; HaMeR 0,793 ± 0,126; MediaPipe + HaMeR 0,831 ± 0,090. Os braços com mão sobem 11 a 12 pontos, os outros quase não mudam, como previsto pelo diagnóstico.
- Leitura: mesma ordem dos braços da Parte A, mas a LSTM treinada do zero fica abaixo da regressão logística com ~50 vídeos por sinal.

### Parte 8: sensibilidade ao enquadramento, HaMeR confirmado pelo MediaPipe (concluída em 13/12/2026)
- Motivo: na Parte B passo 50, o HaMeR dos sinalizadores do grupo ii ficou abaixo do dos outros (0,746 contra 0,816; na Parte A, 0,918 contra 0,936). Regra fixada antes de ver os números: rodar a variante se o padrão se repetisse na Parte B.
- Variante (`--hamer-confirmado`, commit 218011d): a mão do HaMeR só vale se o MediaPipe também a detecta no quadro; a feature é remontada pela regra dos autores com as mãos que sobram.
- Resultado: LR HaMeR 0,916 ± 0,087 e MediaPipe + HaMeR 0,955 ± 0,047; 5 exemplos 0,589 e 0,647; Parte B passo 50 HaMeR 0,770 ± 0,176 e MediaPipe + HaMeR 0,857 ± 0,091.
- Por sinalizador (confirmado menos original), a variante ajuda o grupo ii em todas as 6 comparações (+0,012 a +0,118 na média; S10 de +0,14 a +0,21), ajuda levemente o grupo iii e piora o grupo i (S04 −0,34, S12 −0,24, S03 −0,21, S11 −0,15 nos piores casos).
- Leitura: o fator de fundo são os quadros de repouso, não só as mãos da borda. A variante corrige o grupo ii e tira do treino o repouso que se parecia com o do grupo i.

### Decisão da V1 (check-in 2, parte da V1)
- (a) I3D: levar. Não é o melhor classificador com treino completo, mas é o melhor com 1 e 5 exemplos por sinal, que é o cenário da supervisão fraca.
- (b) MediaPipe: adaptar. É o mais fraco e o mais instável entre sinalizadores sozinho, mas somado ao HaMeR dá o melhor resultado; entra como complemento (locação e movimento).
- (c) HaMeR: levar, com a regra dos autores (Low et al. 2025). A variante confirmada fica como análise de sensibilidade, porque não melhora de forma uniforme.
- Para a V2: classificador da Parte 7 com passo 50 e regra dos autores, configuração principal MediaPipe + HaMeR. A escolha foi fixada pelo critério da reprodução fiel, e não pelo maior número no teste (a variante confirmada deu 0,857).
- O efeito do repouso e do enquadramento motiva tratar a pausa (categoria do CCD-TAAL) na segmentação da Etapa 3, em vez de uma regra de corte nesta etapa.
- DECISÕES PRÓPRIAS desta versão:
  1. Caixa da pessoa pelos pontos do MediaPipe, no lugar do ViTDet dos autores (Parte 3).
  2. Conferência do HaMeR em porcentagem da diagonal da mão (Parte 3).
  3. Braço (c) só com HaMeR, sem os ângulos 3D (Parte 3).
  4. I3D: reamostragem para 25 qps na memória e recorte quadrado da pessoa (Parte 4).
  5. MediaPipe: pixels, origem no ponto médio dos ombros e escala pela distância entre eles (Ranum et al. 2026 também normalizam pela distância entre ombros).
  6. Agregação da Parte A: média e desvio no tempo; HaMeR só nos quadros com mão; fração de quadros com cada mão.
  7. Parte A: busca de C por GroupKFold(4), poucos exemplos por centróide e cosseno, Wilcoxon com correção de Holm.
  8. Parte B: 50 índices uniformes por vídeo; I3D por quadro pela janela de centro mais próximo; LSTM de 1 camada com 128 unidades, dropout 0,2, recorte do gradiente 1,0, paciência 15, validação no sinalizador seguinte, 3 sementes.
  9. Parte B: variante passo 50, justificada pelo diagnóstico das curvas de treino.
  10. Manter as 3 repetições extras do S07 (verificado sem elas).
  11. Variante HaMeR confirmado como sensibilidade, não como padrão.
- Arquivos: `reproducao-comum/resultados/etapa2_v1/` (pastas `comparacao_A`, `comparacao_A_sem_extras`, `comparacao_A_confirmado`, `comparacao_B`, `comparacao_B_passo50`, `comparacao_B_passo50_confirmado`). Modelos da Parte B em `~/dados/minds/modelos/` (fora do git).

### Falta
- Medir o tempo do HaMeR por quadro e decidir o braço (c) (feito em 13/12; ver "Parte 3" acima).
- Medir de novo o tempo do HaMeR num vídeo 1080p do MINDS antes da extração completa. (feito em 13/12; ver "Parte 3" acima)
- Instalar e testar o MediaPipe (feito em 12/12; ver "Parte 2" acima).
- Amostra de Libras (V-LIBRASIL fora do ar em 12/12; alternativa: MINDS-Libras). Sinalizador 1 do MINDS-Libras baixado e conferido (md5) em 13/12. Extraído com bsdtar em modo fluxo, porque o índice do zip (criado no macOS) está corrompido.
- Extrair as três representações, comparar num sinalizante não visto. (sinalizador 1 extraído em 13/12; ver "Parte 4" acima)
- Histograma de confiança do I3D em Libras (para o limiar do artigo 5). (feito em 13/12; ver "Parte 4" acima)
- V1 concluída em 13/12/2026: extração completa e comparação dos três braços (ver Partes 5 a 8 e "Decisão da V1").

## V2 — andamento

### Parte sintética (concluída em 12/12/2026)
- Código: reproducao-comum, commit aaba595 (reproducao_comum/pos_processamento/rastgoo.py; reimplementação a partir da Seção 3.3 do artigo, sem código dos autores).
- Ambiente: micromamba `comum` (Python 3.11.18, NumPy 2.4.6, pytest 9.2); 12 testes passando.
- DECISÕES PRÓPRIAS: (1) além da sequência de rótulos do artigo, a função devolve início e fim de cada sinal em quadros (janela ancorada no quadro central); (2) classificador simulado no teste: logit proporcional à fração de quadros de cada classe na janela + ruído gaussiano.
- Protocolo: 100 sequências de 20 sinais concatenados (45 a 80 quadros cada), 100 classes, janela 50, passo 1, sementes fixas; ruído 0 a 1,0 × limiar 0,3 a 0,8.
- Resultado (resultados/etapa2_v2/metricas_sintetico.csv no reproducao-comum):
  - limiar 0,51: 100% de sequências exatas com ruído ≤ 0,25; 98% com 0,5; 72% com 0,75; 20% com 1,0;
  - limiar baixo (0,3) cria sinais a mais por oscilação na transição (WER até 160%);
  - limiar alto (0,7–0,8) elimina os erros, mas o erro de fronteira sobe de ~6 para ~10–13 quadros.
- Leitura: o 0,51 do artigo só serve com classificador confiante; em Libras (I3D treinado em BSL) o limiar deverá ser ajustado na validação (Etapa 4).
- Limitação: classificador simulado, sem coarticulação; os níveis de ruído não foram calibrados por um modelo real.

### Parte MINDS-Libras: sinais concatenados (concluída em 13/12/2026)
- Código: `reproducao_comum/pos_processamento/metricas_renz.py` e `scripts/etapa2_v2_minds.py` (reproducao-comum, tag etapa2-v2).
- Protocolo (Rastgoo et al. 2024, Seção 4.1: vídeos isolados concatenados sem pré-processamento, um exemplo de cada sinal por sequência): para cada sinalizador de teste e cada repetição 1 a 5, uma sequência com os vídeos dessa repetição em ordem sorteada (até 20 sinais; 60 sequências, 1155 vídeos). Classificador: o LSTM da Parte 7 da V1 (passo 50, regra dos autores) treinado sem o sinalizador da sequência, 3 sementes. Janela de 50 quadros, passo 1, limiar 0,51 e regras do Blank (`rastgoo.segmentar`).
- Métricas: WER e sequências exatas (as do artigo); mF1B e mF1S de Renz et al. 2021, com o código dos autores portado (`metricas_renz.py`, igual ao original em 2955 casos aleatórios; licença MIT), sem corte das pontas como principal (Zhang e Stefanov 2026) e com corte só para comparação. Referência: divisão uniforme com o número verdadeiro de sinais (Renz et al. 2021, Tabela 2).
- Conferência do método com um classificador oráculo (aceita a janela com 60% ou mais de um só vídeo): rótulos 100% certos, mF1B 95, mF1S 91. As métricas medem o classificador e o método, não um defeito da medida.
- Resultado com o limiar do artigo (0,51; média ± desvio das 3 sementes; `resultados/etapa2_v2/minds`):

| Braço | WER | Exatas | Segmentos por sinal | mF1S | mF1S com corte |
|---|---|---|---|---|---|
| Uniforme (sabe o número de sinais) | – | – | 1,0 | 71,1 | 71,1 |
| (a) I3D | 68,7% ± 4,3 | 0% | 1,3 | 16,6 | 22,9 |
| (b) MediaPipe | 148,9% ± 7,4 | 0% | 2,2 | 18,5 | 23,2 |
| (c) HaMeR | 130,5% ± 2,2 | 0% | 2,2 | 28,4 | 33,2 |
| MediaPipe + HaMeR | 96,0% ± 10,4 | 0% | 1,9 | 32,4 | 38,0 |

- O erro dominante é a inserção: 1,3 a 2,2 segmentos por sinal. A ordem dos braços muda em relação à V1: o I3D, pior classificador isolado na Parte 7, insere menos e tem o menor WER.
- mF1B de 4 a 7 em todos os braços e 6,7 na divisão uniforme: a fronteira verdadeira é o corte entre vídeos, no meio do repouso, onde a imagem não muda; acertá-la com tolerância de 1 a 4 quadros (33 a 133 ms) é casual. Nesta V2 a mF1B não é interpretada; a métrica temporal válida é a mF1S. Na Etapa 3 (fronteiras anotadas no BSL Corpus) a mF1B volta a valer.
- Mecanismo (posição do centro de cada segmento dentro do vídeo, limiar 0,51): os segmentos errados caem 2 a 3 vezes mais nas bordas do vídeo (primeiros e últimos 20%: 40% a 51% dos errados contra 17% a 23% dos certos). Nos braços com mão, a mediana dos errados fica em 0,65 a 0,68 (depois do sinal, na volta ao repouso) e a dos certos em 0,37. O classificador nunca viu repouso e transição como "não sinal" no treino e responde com confiança nessas janelas; a outra metade dos erros é confusão de classe, o limite já medido na V1.
- Varredura do limiar (análise feita no teste; não vale como escolha do limiar, que fica para a Etapa 4, na validação), MediaPipe + HaMeR: 0,7: WER 37,3%, mF1S 36,1, 1,2 segmentos por sinal; 0,8: WER 26,6%, mF1S 33,2, 1,0; 0,9: WER 27,6%, mF1S 25,4, 0,8. I3D: 0,7: WER 49,0%; 0,8: 51,2%; 0,9: 62,6%. Subir o limiar corta as inserções, mas a mF1S não passa de 36, metade da divisão uniforme. Coerente com a parte sintética: o 0,51 só funciona com classificador confiante.
- DECISÕES PRÓPRIAS desta parte:
  1. Escala de tempo: sequência reamostrada com passo fixo de 2,76 quadros (mediana de 138 quadros por vídeo ÷ 50), para a janela de 50 cobrir um vídeo típico, como no artigo (vídeos de 47 a 60 quadros).
  2. Métricas nos quadros originais (~30 qps); os limites do segmento vêm da janela ancorada no centro.
  3. Fronteira verdadeira: o último quadro de um vídeo e o primeiro do seguinte (regra de Renz et al. "início e fim de cada sinal"); sem o alargamento dos autores, que não muda o ponto médio.
  4. Protocolo sem corte das pontas como principal.
  5. I3D por quadro vindo da extração de cada vídeo isolado (nas emendas a janela de 16 quadros não mistura dois vídeos; limitação só do braço a).
  6. Resultado por braço: média das 3 sementes; as contagens de Renz são somadas nas 60 sequências antes do F1, como na classe `Metric` dos autores.
  7. 5 sequências por sinalizador (repetições 1 a 5, sem os extras do S07), ordem sorteada com semente fixa (1000 × sinalizador + repetição).

### Decisão da V2
- Pós-processamento de Rastgoo et al. 2024: adaptar. Sobre um classificador de sinais isolados, com o limiar do artigo, ele não separa os sinais no MINDS. O motivo é estrutural (o classificador não modela repouso nem transição), e não de ajuste fino.
- A função fica como decodificador de rótulos: na Etapa 3 V2, sobre um modelo que aprende fronteiras explicitamente (Renz et al. 2021; Zhang e Stefanov 2026); na Etapa 4, com o limiar escolhido na validação.
- Segunda evidência da Etapa 2 (depois da Parte 8 da V1) de que repouso e pausa precisam ser modelados explicitamente; "pausa" é categoria do CCD-TAAL e justifica uma cabeça própria no modelo final.

### Falta
- Aplicar a função sobre saídas por quadro de vídeo contínuo de Libras (depende da amostra de Libras).
- Feito em 13/12/2026 sobre o MINDS-Libras concatenado (ver "Parte MINDS-Libras" e "Decisão da V2").

## Check-in 2 (Etapa 2), 13/12/2026
- Tempo do HaMeR por quadro e decisão do braço (c): 59,6 ms por quadro no vídeo da demo e 68,4 ms em 1080p (1 GPU); braço (c) = HaMeR com a caixa da pessoa pelo MediaPipe (V1, Parte 3).
- I3D × MediaPipe × mãos: com treino completo, MediaPipe + HaMeR é a melhor representação (regressão logística 0,973 de acerto balanceado em sinalizador não visto), seguida de HaMeR (0,930), I3D (0,854) e MediaPipe (0,777), diferenças significativas (Wilcoxon com Holm); com 1 e 5 exemplos por sinal o I3D é o melhor (0,510 e 0,727). A ordem se repete com o LSTM de Rastgoo (0,831 para MediaPipe + HaMeR) e nas análises de sensibilidade (V1, Partes 6 a 8).
- Saída da V2: os sinais não saem separados com o pós-processamento do artigo (V2, Parte MINDS-Libras).
- Histograma de confiança do I3D: mediana de 0,022 a 0,056 por sinalizador, 0,9% a 4,3% das janelas ≥ 0,5; as classes do BSL-1K não servem de pseudo-rótulo em Libras (V1, Partes 4 e 5).
- Decisão sobre o extrator: entrada do modelo = MediaPipe + HaMeR (configuração e orientação das mãos + locação e movimento do corpo); I3D mantido para a supervisão fraca com poucos exemplos; HaMeR pela regra dos autores. Rosto e olhar ainda não foram testados (ablação prevista na contribuição própria).
- Isso serve para a minha contribuição? Sim: define as features do modelo multitarefa e dá duas evidências para modelar pausa e repouso explicitamente (V1, Parte 8; V2).

## PARA A METODOLOGIA (Etapa 2)
Para escolher a representação de entrada do modelo, foram comparadas três representações de vídeo de Libras, seguindo o uso de I3D, pose e features de mão em Momeni et al. (2021) e Varol et al. (2022): (a) embeddings do I3D treinado no BSL-1K, extraídos com o código de Varol et al. (2022) em janelas de 16 quadros; (b) 75 pontos do MediaPipe Holistic (corpo e mãos), normalizados pela posição e pela distância entre os ombros, como em Ranum et al. (2026); e (c) os 288 parâmetros por quadro de configuração e orientação das mãos do HaMeR, extraídos com o script de Low et al. (2025), com a caixa da pessoa obtida dos pontos do MediaPipe. Como o corpus do CCD-TAAL ainda não estava disponível, usou-se o MINDS-Libras (12 sinalizadores, 20 sinais, 1158 vídeos). A extração foi conferida quanto à integridade (nenhum valor inválido) e à concordância entre detectores de mão, o que revelou que o enquadramento varia entre sinalizadores: em alguns, as mãos em repouso ficam visíveis; em outros, cortadas pela borda ou fora do quadro.

A avaliação foi feita com um sinalizador de teste não visto em cada uma de 12 rodadas, como no conjunto de teste independente do sinalizador de Momeni et al. (2022). Em cada vídeo, as representações foram resumidas por média e desvio no tempo e classificadas por regressão logística, com o hiperparâmetro escolhido por validação cruzada entre os sinalizadores de treino; mediu-se também a classificação com 1 e 5 exemplos por sinal (centróide e cosseno). As diferenças foram testadas por Wilcoxon pareado com correção de Holm. A combinação MediaPipe + HaMeR obteve o maior acerto balanceado (0,973), e o I3D o melhor resultado com poucos exemplos (0,727 com 5 por sinal). O mesmo ordenamento apareceu com o classificador temporal de Rastgoo et al. (2024), um LSTM sobre 50 quadros, cujo cronograma de taxa de aprendizado precisou ser alongado (divisão a cada 50 épocas em vez de 10) depois de o diagnóstico das curvas de treino mostrar aprendizado interrompido; mesmo assim, com cerca de 50 vídeos por sinal, o LSTM ficou abaixo da regressão logística (0,831), o que indica um regime de poucos dados para redes temporais treinadas do zero.

Em seguida, o pós-processamento de Rastgoo et al. (2024) foi aplicado sobre os sinais do MINDS concatenados (60 sequências de até 20 sinais), com o classificador de cada rodada, e avaliado pelas métricas do artigo (WER) e pelas de Renz et al. (2021) (mF1S), no protocolo sem corte das pontas de Zhang e Stefanov (2026). Com o limiar do artigo (0,51), o método inseriu de 1,3 a 2,2 segmentos por sinal (WER de 69% a 149%) e obteve mF1S de até 32, contra 71 da divisão uniforme com o número verdadeiro de sinais. Os segmentos errados concentraram-se nas transições e no repouso entre sinais, trechos que o classificador de sinais isolados nunca viu como "não sinal". Elevar o limiar reduziu as inserções (WER de 27% com 0,8), sem recuperar a localização temporal. Concluiu-se que a janela deslizante sobre um classificador de sinais isolados não basta para segmentar, que repouso e pausa precisam ser modelados explicitamente, e que o pós-processamento de Rastgoo et al. (2024) será reaproveitado como decodificador de rótulos sobre um modelo de fronteiras, com o limiar escolhido em validação.

Decisões próprias desta etapa (detalhadas nas partes acima): caixa da pessoa pelo MediaPipe; conferência do HaMeR em porcentagem da diagonal da mão; braço (c) sem os ângulos 3D; reamostragem do I3D na memória e recorte quadrado da pessoa; normalização do MediaPipe pelos ombros; regras de agregação no tempo; protocolo de validação e de poucos exemplos; hiperparâmetros do LSTM não informados no artigo e alongamento do cronograma da taxa; manutenção das repetições extras do S07; variante do HaMeR confirmado pelo MediaPipe tratada como sensibilidade; escala de tempo, fronteira verdadeira e protocolo de métricas da V2. Limitações: MINDS com 20 sinais isolados e 12 sinalizadores; fronteiras da V2 definidas pelos cortes entre vídeos, não por anotação linguística; I3D treinado em BSL; rosto e olhar ainda não avaliados.

## V3 — I3D na entrada, repetida no V-LIBRASIL (17/12/2026)

**Pergunta.** A vantagem de MediaPipe+HaMeR sobre o I3D vista na V1 (MINDS, 20 sinais) se mantém com vocabulário amplo e intérprete não visto?
**Critério (definido antes de rodar).** Se MediaPipe+HaMeR ganhar de novo, o I3D sai da entrada e o fine-tuning do I3D é descartado.
Código no repositório `reproducao-comum`: `scripts/etapa2_v3_*`; resultados em `reproducao-comum/resultados/etapa2_v3/`.

### Dados
- V-LIBRASIL (Rodrigues, 2021, dissertação de mestrado, UFPE). Cópia do Kaggle `davimedio01/v-librasil` (envio de terceiros, não da UFPE), licença CC BY-NC-ND 4.0. Só pesquisa, sem redistribuição: vídeos e features ficam em `~/dados/vlibrasil` e nunca vão para o GitHub. **FORA DA BASE, DECISÃO PRÓPRIA.**
- 4.089 vídeos anunciados; 3 listados em `error.csv` (Congelar_A3, Criança_A3, Poesia_A2; resolução 0×0) → **4.086 vídeos, 1.364 sinais, 3 intérpretes** (1.364 / 1.360 / 1.362 vídeos); 1.358 sinais com 3 intérpretes, 6 com 2.
- Resoluções: 1920×1080 (3.900), 1280×720 (175), 640×352 (11). Taxa variável por vídeo (correção de 18/12/2026, ver abaixo): 29,97/30 qps em 71% dos vídeos, 59,94/60 em 28%, 23,98/24 em 1%. Total 883.417 quadros (~4,1 h).
- A coluna `fps` do `annotations.csv` é, na verdade, o número de quadros (conferido com ffprobe: 389 = 389 quadros).
- Nomes com caracteres proibidos no Windows (`" \ ?` etc.) vieram no zip como U+F000 + código (convenção SMB/CIFS); o organizador trata isso. Vídeos acessados por link simbólico `SinalizadorNN/cCCCC_AN.mp4`; `indice.csv` guarda o nome original.

### Extração
- Mesmos extratores e opções da V1 (`scripts/etapa2_v3_extrair_vlibrasil.sh`), na taxa nativa. DECISÃO PRÓPRIA: a agregação média/desvio é quase invariante à taxa.
- ~9,5 h no total em 3 GPUs (17/12, 04:36–14:10).
- 1 falha do HaMeR, determinística: `c1111_A3` ("Rir (gargalhar)", intérprete 3), `ZeroDivisionError`. Causa: caixa da mão com largura nula em alguns quadros. **Correção** em `hamer_lowetal.selecionar_maos`: caixa com largura ou altura < 1 px → mão ausente naquele quadro (NaN). DECISÃO PRÓPRIA. Não altera nenhuma feature extraída antes (esse caso derrubava o vídeo inteiro). Re-extraído: 418 quadros, mão esquerda 99,5%, direita 100%.
- Resultado: 4.086 vídeos × {MediaPipe, HaMeR, I3D}, sem faltas.

### Protocolo
`scripts/etapa2_v3_comparacao_vlibrasil.py`. Três rodadas deixando um intérprete de fora (treino nos outros dois → no máximo 2 exemplos por sinal). Vetor por vídeo = média e desvio temporais (como na V1).
- Regressão logística: StandardScaler + LogisticRegression, C ∈ {0,01; 0,1; 1; 10} escolhido por GroupKFold(2) sobre os intérpretes de treino (validação), com acerto balanceado. Valores de validação não foram salvos (servem só para escolher C).
- Centroide + cosseno com 1 exemplo (10 sorteios) e com 2 exemplos (sem ajuste).
- McNemar exato sobre os acertos por vídeo, 3 rodadas juntas, MediaPipe+HaMeR × I3D.
- Todos os números abaixo são de **teste** (intérprete nunca visto). Acaso ≈ 1/1.364 ≈ 0,0007. Tempo: 216 s.

### Resultados (acerto balanceado; média ± desvio [mín–máx] das 3 rodadas)

| Representação | Dim. | Regr. logística | top-5 (RL) | 2 exemplos | 1 exemplo |
|---|---|---|---|---|---|
| I3D | 2048 | 0,061 ± 0,032 [0,037–0,098] | 0,151 | 0,046 | 0,029 |
| MediaPipe | 302 | 0,033 ± 0,008 [0,026–0,042] | 0,092 | 0,028 | 0,020 |
| HaMeR | 578 | 0,084 ± 0,024 [0,057–0,105] | 0,208 | 0,071 | 0,050 |
| **MediaPipe+HaMeR** | 880 | **0,117 ± 0,020 [0,096–0,134]** | **0,251** | **0,102** | **0,065** |

Regressão logística por intérprete de teste:

| Intérprete de teste | I3D | MediaPipe | HaMeR | MP+HaMeR | top-5 MP+HaMeR | C (MP+HaMeR) |
|---|---|---|---|---|---|---|
| 1 | 0,098 | 0,042 | 0,105 | **0,134** | 0,286 | 0,1 |
| 2 | 0,037 | 0,032 | 0,057 | **0,096** | 0,226 | 0,01 |
| 3 | 0,050 | 0,026 | 0,090 | **0,123** | 0,240 | 0,1 |

McNemar exato (MP+HaMeR × I3D, 4.086 vídeos):

| Classificador | MP+HaMeR | I3D | só MP+HaMeR acerta | só I3D acerta | p |
|---|---|---|---|---|---|
| Regressão logística | 0,117 | 0,061 | 388 | 159 | 4,3e-23 |
| 2 exemplos | 0,102 | 0,046 | 356 | 124 | 5,1e-27 |

### Decisão da V3
- **LEVAR:** MediaPipe+HaMeR (880 dim.) como entrada do modelo da Fase B.
- **DESCARTAR:** I3D na entrada e fine-tuning do I3D. Critério atingido: MP+HaMeR > I3D em **9 de 9** comparações (3 intérpretes × 3 classificadores), p ≤ 4,3e-23. O HaMeR sozinho também supera o I3D em 9 de 9.
- Observação: o I3D é instável entre intérpretes (0,037–0,098); hipótese não testada: sensibilidade à aparência/gravação de cada pessoa.
- Valores absolutos não comparáveis com a V1 (20 sinais no MINDS, 0,973); o que se compara é a ordem entre as representações, que se manteve.
- Por que o V-LIBRASIL só na Etapa 2: é o único passo cuja conclusão depende do vocabulário (qual representação distingue sinais). As Etapas 3–5 tratam de protocolo de segmentação, pós-processamento e filtragem, que não dependem do conjunto; e o V-LIBRASIL tem só sinais isolados, sem fronteiras contínuas para avaliar segmentação.
- Lembrete para a Fase B: a proteção contra caixa degenerada já está no extrator; vídeos contínuos longos não caem mais por causa de um quadro.

### PARA A METODOLOGIA (Etapa 2, V3)
Para verificar se a superioridade da representação baseada em pose sobre a representação RGB (I3D), observada no MINDS-Libras, se mantinha em condições mais próximas do uso pretendido, a comparação foi repetida no V-LIBRASIL (Rodrigues, 2021; licença CC BY-NC-ND 4.0, uso restrito à pesquisa e sem redistribuição). Foram usados 4.086 vídeos de 1.364 sinais isolados produzidos por 3 intérpretes, após a exclusão de 3 vídeos marcados como corrompidos pelo próprio conjunto. As features foram extraídas na taxa original de cada vídeo (entre 24 e 60 qps; 71% a ~30 qps) com os mesmos extratores e parâmetros da comparação anterior; quadros em que o retângulo da mão, derivado dos pontos do ViTPose, tinha área nula foram tratados como mão ausente. O protocolo deixou um intérprete de fora: cada intérprete foi usado como teste com treino nos outros dois (no máximo 2 exemplos por sinal). Sobre o vetor agregado (média e desvio-padrão temporais) foram aplicados regressão logística, com regularização escolhida por validação agrupada por intérprete, e classificação por centroide com similaridade de cosseno usando 1 e 2 exemplos; a métrica foi o acerto balanceado. MediaPipe+HaMeR obteve o maior acerto nos três classificadores e nos três intérpretes de teste (regressão logística: 0,117 ± 0,020 contra 0,061 ± 0,032 do I3D; teste exato de McNemar, p = 4,3 × 10⁻²³), e o HaMeR isolado também superou o I3D em todos os casos. Com base nisso, o I3D foi retirado da entrada do modelo e seu ajuste fino foi descartado. Os valores absolutos não são comparáveis aos obtidos no MINDS-Libras (20 classes); o que se avalia é a ordem entre as representações, que se manteve.


## V4 — rosto e olhar no V-LIBRASIL (18/12/2026)

**Pergunta.** Features de rosto e de olhar somam a MediaPipe + HaMeR no reconhecimento de sinais
isolados, com intérprete não visto?
**Critério (definido antes de rodar).** Se MP + HaMeR + rosto + olhar for significativamente pior
que MP + HaMeR (LR, McNemar exato, p < 0,05), rosto e olhar entram na Fase B só como ablação;
caso contrário, entram na entrada do modelo, com ablação.
Código no `reproducao-comum`: `reproducao_comum/comparacao/rosto.py`, `scripts/etapa2_v4_rosto_vlibrasil.py`
(importa as funções do script da V3: protocolo idêntico). Resultados em `reproducao-comum/resultados/etapa2_v4/`.

### Extração
- MediaPipe HolisticLandmarker (o mesmo da V1) com `--face`: 478 pontos da face, incluindo as íris
  (468–477). Pasta nova `features/mediapipe_face`; as features da V1–V3 não foram tocadas.
- 4.086 vídeos, sem falhas, 11:57–12:31 (CPU, 16 em paralelo). Rosto presente em 100% dos quadros
  no vídeo conferido; centro da íris entre os cantos do olho correto em 100% dos quadros (200 vídeos).

### Features (DECISÃO PRÓPRIA; a base aponta a importância dos não manuais — Bragg et al. 2019 —
mas não traz método)
- rosto (68): 34 pontos de sobrancelhas, olhos, boca, nariz e queixo, centrados entre os olhos,
  girados para tirar a inclinação da cabeça e escalados pela distância entre os olhos;
- cabeça (3): inclinação e posição do nariz em relação aos olhos;
- olhar (4): posição da íris ao longo e acima/abaixo de cada olho (aproximação 2D, não rastreador).
- Por vídeo: média e desvio no tempo (rosto + cabeça: 142, + fração com rosto = 143; olhar: 8).

### Resultados (acerto balanceado; média de 3 rodadas; acaso ≈ 0,0007)

| Configuração | Dim. | Regr. logística | top-5 | 2 exemplos | 1 exemplo |
|---|---|---|---|---|---|
| **MediaPipe + HaMeR** | 880 | **0,117 ± 0,020** | **0,251** | **0,102** | **0,065** |
| + olhar | 888 | 0,114 ± 0,018 | 0,245 | 0,103 | 0,065 |
| + rosto | 1.023 | 0,110 ± 0,009 | 0,236 | 0,091 | 0,058 |
| + rosto + olhar | 1.031 | 0,108 ± 0,010 | 0,236 | 0,091 | 0,058 |
| rosto sozinho | 143 | 0,003 | 0,012 | 0,003 | 0,003 |
| olhar sozinho | 8 | 0,001 | 0,005 | 0,000 | 0,002 |

McNemar exato (contra MediaPipe + HaMeR, 3 rodadas juntas):

| Acréscimo | LR (só acréscimo acerta / só referência acerta, p) | 2 exemplos |
|---|---|---|
| + rosto + olhar | 109 / 147, p = 0,021 | 67 / 114, p = 0,0006 |
| + rosto | 111 / 143, p = 0,052 | 65 / 111, p = 0,0007 |
| + olhar | 24 / 40, p = 0,06 | 8 / 5, p = 0,58 |

### Decisão da V4
- **Adaptar.** Pelo critério, rosto + olhar ficou significativamente pior (p = 0,021): fora da entrada
  padrão; entram como **ablação no CCD-TAAL**, avaliados nas fronteiras de sentença e nas categorias.
- O rosto quase não carrega a identidade do sinal isolado (0,003 sozinho); o olhar é neutro.
  Hipótese não testada: as 143 dimensões do rosto somam ruído a um classificador com 2 exemplos por sinal.
- A extração com `--face` passa a fazer parte do pipeline do CCD-TAAL (custo baixo).
- Limitação: sinais isolados, de citação, não têm marcação de sentença, apontamentos nem boias;
  o papel esperado do rosto e do olhar não é medido aqui.

### PARA A METODOLOGIA (Etapa 2, V4)
Para avaliar as modalidades não manuais, os 478 pontos da face estimados pelo MediaPipe foram
convertidos em features de expressão (34 pontos de sobrancelhas, olhos, boca, nariz e queixo,
normalizados pela posição e pela distância entre os olhos e corrigidos quanto à inclinação da
cabeça), de orientação da cabeça e de olhar (posição relativa da íris em cada olho). No V-LIBRASIL,
com o mesmo protocolo de intérprete não visto, somá-las a MediaPipe + HaMeR reduziu o acerto
balanceado da regressão logística de 0,117 para 0,108 (teste exato de McNemar, p = 0,021); isoladas,
ficaram próximas do acaso. Como sinais isolados não contêm a marcação de sentença nem as categorias
em que se espera a contribuição do rosto e do olhar, essas modalidades foram mantidas como ablação
nos dados contínuos do CCD-TAAL.

### Correção (18/12/2026): taxa de quadros do V-LIBRASIL
O valor "60000/1001 qps" veio do ffprobe de um único vídeo. Contando os 4.086 `.json` do MediaPipe:
29,97 qps em 2.706 vídeos e 30 em 186 (71%); 59,94 em 885 e 60 em 250 (28%); 23,98 em 22 e 24 em 37
(1%, só o intérprete 3). Os resultados da V1 a V4 não mudam (vetor por vídeo = média e desvio no tempo);
corrigidas só as frases sobre a taxa. Para a Fase B, a taxa comum da entrada fica registrada em
`modelo-libras/docs/esquema_base.md` (seção 6) como decisão pendente.


## V5 — rosto por grupo (25/12/2026): pergunta e regras, escritas antes de rodar

- **Pergunta:** a V4 (rosto e olhar) baixou o acerto de 0,117 para 0,108 (p = 0,021). O que piorou foi o rosto, ou foram pontos demais para 2 exemplos por sinal?
- **Código:** reproducao-comum, `scripts/etapa2_v5_rosto_por_grupo.py` e `configs/etapa2_v5.yaml`; as features são as da V4. A V4 não foi editada.
- **O que roda:** corpo e mãos mais cada grupo sozinho (boca, 24 números por quadro; sobrancelhas e olhos, 36; cabeça, 3; olhar, 4); mais 9 descritores no lugar dos pontos crus; mais tudo cru
  (a V4 refeita); e um controle, o rosto de outro vídeo do mesmo intérprete. Mesmo protocolo: 3 intérpretes, um fora por vez, McNemar por vídeo.
- **Regras** (inteiras no topo do script): "pontos demais" se o cru piorar, os descritores não piorarem e ganharem do cru; "o rosto" se os descritores também piorarem; grupo que não piora ganha
  linha própria na ablação do CCD-TAAL; a versão principal é a compacta se acertar mais que a crua.
- **Um cuidado a mais:** a regressão logística do scikit-learn pode parar cedo demais com 1.364 classes. Tudo é feito também com a tolerância 1e-6; se as duas discordarem, vale essa.
- Agrupar o rosto e usar descritores: **DECISÃO PRÓPRIA**. V-LIBRASIL: **FORA DA BASE**, só pesquisa. É sinal isolado: só diz quais grupos vale medir em Libras contínua. Não é resultado da
  dissertação.


## V5 — rosto por grupo: resultado (25/12/2026)

4086 vídeos, 3 intérpretes, 1.364 sinais. Acerto balanceado, média das 3 rodadas; p do McNemar exato contra corpo+mãos, em (só com o acréscimo : só sem ele).

| Entrada | colunas a mais | LR como na V4 | LR convergida | p (convergida) | centróide, 2 exemplos |
|---|---|---|---|---|---|
| corpo+mãos | — | 0.117 | 0.117 | — | 0.102 |
| + boca | 48 | 0.117 | 0.120 | 0.393 (89 : 77) | 0.104 |
| + sobrancelhas_olhos | 72 | 0.109 | 0.108 | 0.009 (72 : 108) | 0.096 |
| + cabeca | 6 | 0.117 | 0.119 | 0.332 (30 : 22) | 0.103 |
| + olhar | 8 | 0.114 | 0.119 | 0.497 (30 : 24) | 0.103 |
| + compacto | 18 | 0.120 | 0.121 | 0.111 (59 : 42) | 0.103 |
| + cru (a V4) | 151 | 0.108 | 0.107 | 0.007 (100 : 143) | 0.091 |
| + cru de outro vídeo (controle, média de 3) | 151 | 0.089 | 0.088 | — | 0.082 |

Cada grupo sozinho, sem corpo nem mãos (o acaso é 0,001): boca 0.005, sobrancelhas_olhos 0.003, cabeca 0.002, olhar 0.001, compacto 0.005, cru 0.005 (LR convergida).
Passos até parar (mediana): 52 na LR como na V4, 166 na convergida.

1. **Rosto ou pontos demais? PONTOS DEMAIS.** Com a LR da V4 seria: pontos demais.
2. **Grupos com linha própria no CCD-TAAL:** boca, cabeca, olhar, compacto (p com Holm: boca 0.995, sobrancelhas_olhos 0.045, cabeca 0.995, olhar 0.995, compacto 0.444).
3. **Versão principal do rosto no CCD-TAAL:** compacto.
