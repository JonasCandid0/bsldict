# Resultados — Reprodução de Momeni et al. (2021) / Varol et al. (2022), Etapa 2

| Versão | O que é | Situação | Decisão |
|---|---|---|---|
| V1 | Demo dos autores + comparação I3D × MediaPipe × mãos em Libras | Em andamento (demo e MediaPipe concluídos) | — |
| V2 | Pós-processamento de Rastgoo et al. (2024) (código em reproducao-comum) | Em andamento (parte sintética concluída) | — |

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

### Falta
- Medir o tempo do HaMeR por quadro e decidir o braço (c) (feito em 13/12; ver "Parte 3" acima).
- Medir de novo o tempo do HaMeR num vídeo 1080p do MINDS antes da extração completa. (feito em 13/12; ver "Parte 3" acima)
- Instalar e testar o MediaPipe (feito em 12/12; ver "Parte 2" acima).
- Amostra de Libras (V-LIBRASIL fora do ar em 12/12; alternativa: MINDS-Libras). Sinalizador 1 do MINDS-Libras baixado e conferido (md5) em 13/12. Extraído com bsdtar em modo fluxo, porque o índice do zip (criado no macOS) está corrompido.
- Extrair as três representações, comparar num sinalizante não visto. (sinalizador 1 extraído em 13/12; ver "Parte 4" acima)
- Histograma de confiança do I3D em Libras (para o limiar do artigo 5). (feito em 13/12; ver "Parte 4" acima)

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

### Falta
- Aplicar a função sobre saídas por quadro de vídeo contínuo de Libras (depende da amostra de Libras).

