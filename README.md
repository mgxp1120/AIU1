# AIU1 — fundação neural e dataset

O AIU1 está em desenvolvimento. Esta branch contém a arquitetura e o pipeline de treino, além da primeira camada nativa Windows. Não há checkpoint treinado publicado e não há ainda um upscaler integrado ao pipeline de apresentação de jogos.

## O que existe

- Modelo espacial próprio em PyTorch com blocos residuais separáveis, atenção de canal/espacial e reconstrução residual.
- Exatamente três perfis (1280×720, 960×540 e 854×480 → 1920×1080) e cinco níveis de potência.
- Degradação sintética online, treino AdamW, AMP CUDA opcional, EMA, checkpoint retomável e métricas PSNR/SSIM.
- Inferência de imagem estática e exportação ONNX por perfil/potência.
- Núcleo C++20: enumeração DXGI, catálogo de janelas, Windows.Graphics.Capture e fila limitada de quadros.
- Wrapper ONNX Runtime opcional, DirectML-first/CPU fallback, validação FP32 NCHW RGB e CLI de inferência sintética.

## Sobre os seus materiais

A branch contém 22 screenshots JFIF e 14 arquivos ZIP de materiais. Eles ainda não tinham sido usados para treinar pesos. O catálogo assets/catalog.json identifica screenshots de floresta, vegetação, terreno, cidades, corrida, cenas subaquáticas e várias interfaces/HUDs. Os nomes dos pacotes incluem casca, folhagem, grama, folhas, solo, madeira e azulejos. O conteúdo interno dos ZIPs só é inspecionado quando o preparador de dataset é executado localmente.

Screenshots e mapas de cor/albedo podem ser usados como alvos HR. O preparador exclui mapas de normais, roughness, metallic, height/displacement, AO, opacity e mapas ORM: eles codificam propriedades que não são cores e ensinariam a rede a inventar cores incorretas. ZIPs Blender são listados para renderização/exportação separada, não tratados como imagens automaticamente.

Os originais e ZIPs não são modificados nem reempacotados no dataset. O resultado fica em datasets/aiu1/.

## Preparar o dataset local

Na raiz do repositório, com Python 3.12 e dependências instaladas:

~~~powershell
python -m pip install -r requirements-train.txt
python tools/prepare_training_data.py --assets-root "Imagens e modelos pra IA" --catalog assets/catalog.json --output datasets/aiu1
~~~

O preparador extrai apenas imagens que pareçam ser mapas RGB de cor/albedo/diffuse/emission. Mapas de dados PBR (normal, roughness, metalness, displacement, height, AO etc.) ficam de fora. Arquivos de nome ambíguo também ficam de fora por padrão; --include-ambiguous-textures permite incluí-los depois de inspeção manual.

Screenshots e texturas são convertidos para JPEG RGB de alta qualidade no dataset derivado. PNG com transparência usa composição em cinza neutro. O relatório prepare_report.json lista itens aceitos e recusados.

## HUDs: prioridade com anotação real

O repositório identifica quais screenshots têm HUD, mira, minimapa, painel ou texto, mas as tags não informam coordenadas exatas. Não inventei caixas de HUD automaticamente. O script gera datasets/aiu1/hud_annotations.template.json; edite nele as regiões visíveis em cada screenshot, usando retângulos normalizados [x, y, largura, altura] entre 0 e 1. Exemplo:

~~~json
{
  "annotations": {
    "caminho/da/screenshot.jfif": [
      [0.02, 0.84, 0.22, 0.13],
      [0.46, 0.44, 0.08, 0.12]
    ]
  }
}
~~~

Depois, gere novamente o dataset passando --hud-annotations datasets/aiu1/hud_annotations.json. No treino, os pixels dentro das regiões anotadas recebem peso configurável (--hud-weight, padrão 4). Isso reforça a fidelidade de texto, ícones e mira. Sem coordenadas anotadas, o modelo não recebe uma máscara HUD específica.

## Como o treino usa alta e baixa qualidade

Cada screenshot/material elegível é tratado como referência HR. A cada época, o pipeline gera uma entrada LR alinhada por reamostragem, blur, ruído e variação de cor. Assim temos pares sintéticos (LR derivada, HR original), sem fingir que as imagens são capturas emparelhadas do mesmo jogo/frame. Texturas PBR aumentam variedade de padrões de superfície, mas não substituem cenas de jogo completas nem ensinam geometria, sombras dinâmicas ou movimento.

Treino recomendado para começar, após revisar o dataset e preencher as anotações de HUD:

~~~powershell
python -m aiu1.training.train --data-dir datasets/aiu1 --output-dir runs/aiu1-materials --epochs 20 --batch-size 2 --patch-size 192 --device cpu --hud-weight 4
~~~

Em GPU NVIDIA CUDA, use --device cuda e AMP pode ser ativado automaticamente. RX 560 não é CUDA; por isso este comando usa CPU, a menos que exista um backend PyTorch compatível instalado e integrado. Não prometemos aceleração DirectML no treinamento atual. Um dataset de algumas dezenas de referências é adequado para smoke test/ajuste inicial, não para alegar um modelo universal ou alta qualidade de produção. Faça mais ciclos com datasets licenciados maiores e screenshots reais adicionais.

O treino agrupa todas as imagens de cada ZIP e cada screenshot no mesmo lado da divisão treino/validação, para reduzir vazamento de variantes quase idênticas. Os arquivos latest.pt, best.pt e metrics.jsonl são produzidos localmente.

## Inferência e exportação

~~~powershell
python -m aiu1.inference.image --checkpoint runs/aiu1-materials/best.pt --input frame.png --output output-1080p.png --mode Qualidade --power Alta
python -m aiu1.inference.export_onnx --checkpoint runs/aiu1-materials/best.pt --output-dir exported
~~~

A inferência de imagem é ferramenta de validação, não captura nem intercepta jogos.

## Núcleo nativo e limitações

A pasta native/ fornece enumeração de GPUs/janelas, Windows.Graphics.Capture e um wrapper ONNX Runtime opcional. O caminho ONNX de diagnóstico valida um modelo e executa uma inferência sintética. O build CI padrão usa um stub sem runtime terceiro.

Ainda faltam: compilar o pacote ONNX Runtime/DirectML real, conectar captura → conversão de textura → inferência em cada quadro → swap chain de apresentação, GPU-resident/zero-copy, reconstrução temporal, proteção HUD em tempo real, interface Qt/QML integrada e testes de FPS/latência em GPU física. O wrapper de inferência atual ainda usa tensores CPU-backed.

## Testes

~~~powershell
python -m pytest -q
~~~
