# AIU1 — Neural Upscaler experimental

AIU1 é um projeto em desenvolvimento para reconstrução espacial de imagens de jogos. A prioridade é melhorar detalhes sem criar serrilhado, preservar HUD/mira/textos, manter latência baixa e funcionar em GPUs de entrada. Ainda não é um produto final nem um upscaler em tempo real completo.

## O que já está implementado

- Rede própria em PyTorch com blocos residuais separáveis, atenção de canal/espacial e cabeças de reconstrução subpixel PixelShuffle 2× e 3×.
- Quatro perfis fixos de entrada para saída 1920×1080: 1280×720, 960×540, 854×480 e 640×360 (Ultra-desempenho).
- Cinco níveis: Desativada, Leve, Equilibrada, Alta e Máxima.
- Pipeline de treino com degradação sintética, AdamW, EMA, checkpoints retomáveis, PSNR/SSIM e comparação com bicúbico em grupos reservados.
- Preparação dos 22 screenshots e dos pacotes PBR; o primeiro experimento aceitou 91 imagens de albedo/cor e descartou mapas de dados que não devem ser tratados como RGB.
- Amostragem por grupo de origem, crops orientados por tags de HUD e máscaras fracas de regiões prováveis. Anotações manuais continuam tendo prioridade e peso maior.
- Exportação de 20 grafos ONNX (4 perfis × 5 potências), C++20/Windows Graphics Capture e runtime ONNX Runtime/DirectML opcional.
- Prévia de interface Qt 6/QML com configuração de perfis, diagnóstico de GPU/janelas, seleção de ONNX e validação por inferência de teste.
- Reconstrução temporal experimental integrada ao loop ao vivo: estimativa de movimento por blocos em luminância reduzida, reprojeção do frame anterior, confiança por erro de correspondência e corte de cena para descartar histórico incompatível.

## Treinamento experimental

O workflow GitHub Actions baixa até 256 imagens HR do DIV2K (amostradas ao longo do conjunto), além das referências CC0 do Poly Haven, prepara os screenshots e materiais locais, treina por 40 épocas em CPU, avalia em grupos reservados e exporta 20 ONNX (4 perfis × 5 potências) na próxima execução concluída. O resultado é publicado como artefato temporário do workflow, não como versão final. O job tem limite de 180 minutos; o treino pode ser interrompido por limite de tempo ou disponibilidade do runner.

O primeiro experimento de 10 épocas gerou pesos reais, mas o ganho sobre bicúbico foi praticamente zero (aprox. 0,0005 dB em PSNR). Esse checkpoint é apenas uma linha de base; não deve ser usado como prova de reconstrução avançada.


### Resultado do retreinamento completo (28/12/2026)

O workflow `AIU1 full dataset retraining` concluiu 40 épocas em CPU e publicou 15 modelos ONNX para os três perfis originais no artefato `aiu1-trained-experimental-model` (execução GitHub Actions 52250025808). A preparação registrou 417 imagens: 256 DIV2K, 91 mapas de albedo/cor, 48 imagens externas CC0 do Poly Haven e 22 screenshots; 341 grupos de origem. A validação reservou 87 imagens e comparou cada potência com bicúbico usando a mesma entrada LR sintética.

Ganhos medidos de PSNR sobre bicúbico: Qualidade +0,348 a +0,365 dB; Equilibrado +0,355 a +0,363 dB; Desempenho +0,073 a +0,080 dB. Os ganhos de SSIM foram, respectivamente, aproximadamente +0,010 a +0,011, +0,014 a +0,015 e +0,0028 a +0,0030. Isso é uma melhoria mensurável neste conjunto, mas ainda modesta. O próprio relatório classifica a validação como pequena e diagnóstica, não como benchmark de generalização.

Nenhuma screenshot teve retângulos HUD anotados manualmente nesta execução (0 imagens anotadas); apenas priors fracas foram usadas em 11 imagens de treino. A estrutura dos 15 grafos originais passou pelo `onnx.checker`; a primeira tentativa de inferência ONNX Runtime falhou por um caminho de importação do script de CI, que já foi corrigido. A validação completa dos modelos treinados e o desempenho na RX 560 continuam pendentes.

O treinamento usa pares sintéticos: cada imagem HR é reduzida e degradada online para produzir sua entrada LR. Isso não equivale a capturar a mesma cena de jogo em duas resoluções reais. Texturas de albedo ajudam a aprender padrões de superfície, mas não substituem variedade de cenas completas, sombras dinâmicas ou movimento.

### HUD, mira e textos

O catálogo identifica screenshots com tags como hud, first_person_hud, crosshair, minimap_hud, dashboard_hud, inventory_ui e small_text.

- Screenshots marcados recebem crops orientados por nove âncoras da tela para aumentar a chance de amostrar regiões de interface.
- Tags permitem máscaras fracas de regiões prováveis (por exemplo, centro para mira e cantos superiores para minimapa). Essas máscaras têm intensidade menor porque a posição exata não é conhecida.
- Retângulos normalizados adicionados manualmente ao template são tratados como rótulos de alta confiança e substituem as priors fracas naquela imagem.

O template é produzido em datasets/aiu1/hud_annotations.template.json dentro do artefato de treino. As imagens HUD também são usadas como alvos RGB mesmo sem máscara, mas a prioridade precisa depende de localização correta.

## Como preparar e treinar localmente

Na raiz do repositório, com Python 3.12:

~~~powershell
python -m pip install -r requirements-train.txt
python tools/prepare_training_data.py --assets-root "Imagens e modelos pra IA" --catalog assets/catalog.json --output datasets/aiu1
python -m aiu1.training.train --data-dir datasets/aiu1 --output-dir runs/aiu1 --epochs 60 --batch-size 4 --patch-size 128 --learning-rate 0.0003 --device cpu --hud-weight 4 --validation-fraction 0.2
python tools/evaluate_checkpoint.py --checkpoint runs/aiu1/best.pt --data-dir datasets/aiu1 --output runs/aiu1/evaluation.json
python -m aiu1.inference.export_onnx --checkpoint runs/aiu1/best.pt --output-dir runs/aiu1/onnx
~~~

A RX 560 não é CUDA. O treino atual usa CPU; o backend DirectML é usado no caminho nativo de inferência, não automaticamente no PyTorch. A qualidade só deve ser considerada suficiente depois de comparar visualmente várias capturas e confirmar ganhos consistentes em dados reservados.

## Interface e núcleo Windows

A interface Qt 6/QML mostra as quatro resoluções, cinco níveis, janelas candidatas, adaptadores DXGI, status do ONNX Runtime e valida o modelo com inferência sintética. O modo ao vivo conecta Windows Graphics Capture, fila de readback D3D11, pré-processamento CPU, inferência ONNX e saída experimental em overlay Win32.

A captura usa Windows.Graphics.Capture e mantém a textura D3D11 fora do callback. A fila circular de staging tenta recolher apenas frames cuja cópia GPU→CPU terminou, descartando frames antigos quando há atraso. O caminho ao vivo converte a imagem para tensor na CPU, executa ONNX Runtime e apresenta o resultado numa janela layered Win32 sobre a área cliente do jogo. O overlay é experimental: usa DIB/GDI + UpdateLayeredWindow, não composição D3D11.

## Reconstrução temporal experimental

O núcleo temporal estima deslocamento entre blocos de luminância em uma grade reduzida de 160×90, com busca local e checagem forward/backward para rejeitar correspondências inconsistentes. O campo de movimento reprojeta a saída neural anterior sobre o frame atual. A contribuição temporal é limitada a 22% e ponderada pelo erro de correspondência; pixels sem confiança suficiente ou fora dos limites não recebem histórico. Uma média elevada de erro aciona detecção de corte de cena e impede a reutilização do frame anterior. A primeira imagem apenas inicializa o histórico.

Essa implementação é uma base temporal real, mas ainda não equivale a optical flow denso de alta qualidade: não há vetores de movimento fornecidos pelo jogo nem rede neural temporal. A checagem forward/backward reduz a influência de blocos inconsistentes, mas não resolve todos os casos de oclusão e desoclusão. O algoritmo é CPU e pode custar tempo adicional por frame; o benchmark e o ajuste da força temporal precisam ser feitos em jogos reais. Os testes nativos cobrem estabilidade em frame repetido, deslocamento sintético e corte abrupto de cena.

## Ainda falta para chamar de pronto

- Validar o overlay em jogos e monitores reais; fullscreen exclusivo, HDR, anti-cheat e múltiplos monitores ainda não foram testados.
- Remover transferências CPU desnecessárias e construir um caminho GPU-resident com buffers e I/O binding compatíveis com DirectML.
- Aprimorar tratamento de oclusões/desoclusões, movimento rápido e objetos com padrões repetitivos.
- Validação de HUD em coordenadas reais e mais variedade de jogos/capturas.
- Benchmark de FPS, latência, uso de VRAM e estabilidade na RX 560 física.
- Testes visuais com artefatos e comparação A/B contra bicúbico/FSR.

A CI compila a prévia da interface e valida o ONNX Runtime em runner Windows. Isso não comprova FPS nem compatibilidade de DirectML na RX 560. A PR permanece draft até a validação do produto.


## Dados externos de super-resolução (opcional)

Para ampliar a variedade de imagens HR sem colocar datasets grandes no Git, baixe o DIV2K diretamente do host oficial ETH Zurich:

```powershell
python tools/download_div2k.py --split train
```

O download de treino contém centenas de imagens HR e exige bastante espaço e banda. Para adicionar as imagens ao manifesto AIU1:

```powershell
python tools/prepare_training_data.py --assets-root "Imagens e modelos pra IA" --catalog assets/catalog.json --extra-images-root external/DIV2K/DIV2K_train_HR --output datasets/aiu1
```

Pode repetir `--extra-images-root` para incluir outras pastas de imagens. Cada imagem externa recebe um grupo de origem independente, evitando que crops da mesma imagem apareçam simultaneamente no treino e na validação. As entradas são convertidas em RGB e degradadas sinteticamente durante o treino; não são pares reais LR/HR de uma captura de jogo.

**Licença e uso:** o DIV2K é distribuído para fins de pesquisa acadêmica; confira os termos do dataset antes de redistribuir imagens ou usar os dados em produto comercial. O AIU1 baixa os arquivos apenas localmente e não os inclui no repositório. Fonte: ETH Zurich, https://data.vision.ee.ethz.ch/cvl/DIV2K/.


## Dados externos CC0 para treino

O workflow baixa até 48 mapas RGB diffuse/albedo do Poly Haven, com preferência por resolução 1K e limite de 16 MB por arquivo, para ampliar a diversidade de superfícies. O downloader exclui mapas técnicos (normal, roughness, metalness, displacement, AO etc.) e registra origem/licença em datasets/polyhaven_cc0/polyhaven_report.json. Esses materiais ajudam a aprender padrões de superfície, mas não substituem screenshots reais de jogos nem dados temporais. Poly Haven publica seus assets sob CC0 e documenta o uso da API e requisitos de atribuição em https://polyhaven.com/our-api. O projeto deve manter crédito visível a Poly Haven caso distribua material derivado do uso da API.

A licença do DIV2K restringe seu uso a pesquisa acadêmica; o workflow de treinamento baixa uma seleção para experimentação interna, mas não redistribui as imagens no pacote do aplicativo. Não trate os dados nem modelos derivados como liberados para uso comercial sem revisar os termos aplicáveis. O pipeline também usa materiais CC0 do Poly Haven e assets fornecidos pelo usuário.

## Inicialização simplificada no Windows

Ao extrair o pacote, mantenha a pasta `models` ao lado de `aiu1_app.exe`. O aplicativo procura automaticamente o arquivo ONNX que corresponde à resolução e potência selecionadas, incluindo subpastas como `models/baseline-experimental`, e tenta validar o modelo ao iniciar. Ao trocar resolução ou potência, procura e valida novamente o arquivo correspondente. Se não encontrar o modelo, informa o nome esperado e mantém a seleção manual disponível. Se DirectML não tiver adaptador físico enumerável, a validação usa CPU automaticamente e informa o fallback. A primeira execução ainda exige extrair o ZIP e abrir `aiu1_app.exe`; não há instalador nem atualização automática nesta etapa.


## Retreinamento experimental concluído — 28/12/2026

O workflow `AIU1 full dataset retraining` terminou com sucesso na versão anterior de três perfis; o novo perfil Ultra-desempenho (640×360 → 1920×1080) foi adicionado ao código e exige retreinamento/exportação próprios antes de ser distribuído. O conjunto preparado registrou 417 imagens: 22 screenshots de jogos, 256 imagens HR do DIV2K, 91 mapas de albedo/cor dos pacotes locais e 48 referências RGB CC0 do Poly Haven. O split reservou 87 imagens de validação e separou 341 grupos de origem. Nenhuma screenshot recebeu anotação manual de HUD; 11 receberam apenas priors fracas geradas por tags.

**Comparação automatizada contra bicúbico:** em 87 imagens reservadas, com degradação sintética determinística e entradas idênticas, os ganhos médios de PSNR foram:

| Perfil | Leve | Equilibrada | Alta | Máxima |
|---|---:|---:|---:|---:|
| Qualidade (1,5×) | +0,348 dB | +0,360 dB | +0,365 dB | +0,365 dB |
| Equilibrado (2×) | +0,355 dB | +0,361 dB | +0,363 dB | +0,363 dB |
| Desempenho (2,248×) | +0,073 dB | +0,077 dB | +0,078 dB | +0,080 dB |\n| Ultra-desempenho (3×) | Aguardando novo treino e validação | Aguardando | Aguardando | Aguardando |

Os ganhos de SSIM também foram positivos nesse teste. O resultado é uma melhoria mensurável sobre bicúbico no cenário sintético avaliado, mas **não comprova qualidade em jogos reais nem generalização ampla**. O próprio relatório classifica o split como pequeno e diagnóstico. O modelo ainda é uma rede espacial compacta que adiciona um residual aprendido à base bicúbica; não é uma rede temporal, não recebe vetores de movimento do jogo e não foi treinada com pares LR/HR capturados simultaneamente de jogos.

O workflow anterior exportou 15 modelos ONNX para os três perfis originais e todos passaram pelo `onnx.checker`. Isso valida a estrutura dos grafos, não substitui uma inferência de ponta a ponta em hardware real. A CI Windows compilou a aplicação Qt/MSVC, executou os testes nativos, verificou ONNX Runtime com um modelo identidade de smoke test e publicou o runtime. Ainda falta executar inferência de ponta a ponta com os modelos treinados, concluir o novo treinamento do perfil Ultra-desempenho, comparar imagens visuais e medir FPS/latência na RX 560 física.

O aplicativo procura automaticamente os nomes de modelo correspondentes ao perfil e potência em `models/`, incluindo subpastas. O pacote Windows deve manter `models/baseline-experimental/` ao lado do executável.

**Próximas validações obrigatórias:** inferência real dos 20 grafos com ONNX Runtime, inspeção visual em screenshots de jogos fora do treino, anotação manual de HUD, testes de movimento/oclusão, benchmark na RX 560 e validação de captura/overlay em jogos reais. Até lá, o AIU1 continua experimental e a PR permanece draft.
