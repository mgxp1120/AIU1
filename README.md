# AIU1 — fundação neural

Este repositório começa a implementação do AIU1 a partir de recursos de referência. A branch base não continha aplicação, motor, modelo treinado ou pipeline preexistente. Esta etapa constrói uma fundação de ML real, sem afirmar que a captura de jogos ou o executável final já existem.

## O que esta etapa implementa

- Arquitetura neural própria para super-resolução: blocos residuais depthwise-separable, atenção de canal/espacial e reconstrução residual sobre uma referência bicúbica.
- Cinco níveis de potência com caminhos neurais distintos: Desativada, Leve, Equilibrada, Alta e Máxima.
- Exatamente três perfis fixos de entrada, todos com saída de referência 1920×1080.
- Degradação sintética online: blur, reamostragem com filtros variados, ruído e pequenas variações de cor.
- Dataset de imagens HR locais, divisão treino/validação determinística, treino AdamW, AMP CUDA opcional, EMA, checkpoints retomáveis e métricas PSNR/SSIM.
- Inferência neural em imagem estática após treinamento e exportação ONNX opcional por perfil.
- Inventário versionado dos materiais preexistentes.
- CI Windows para testes unitários de CPU.

## Ainda não implementado

- Aplicativo Qt/QML e núcleo C++20.
- Captura em tempo real (Windows.Graphics.Capture / Desktop Duplication).
- Inferência nativa ONNX Runtime/DirectML, CUDA, OpenVINO ou Vulkan.
- Reconstrução temporal, detector HUD em tempo real, benchmarks de jogos e empacotamento do aplicativo Windows.
- Pesos treinados distribuídos. Este commit não cria nem declara nenhum checkpoint pronto.

**Atenção:** compilar ou passar testes unitários não comprova desempenho em jogos. A arquitetura só reconstrói padrões aprendidos depois de ser treinada e validada com um conjunto adequado.

## Perfis de resolução

| Perfil | Entrada | Saída |
|---|---:|---:|
| Qualidade | 1280×720 | 1920×1080 |
| Equilibrado | 960×540 | 1920×1080 |
| Desempenho | 854×480 | 1920×1080 |

O perfil Desempenho tem diferença de proporção inferior a 0,1% em relação a 16:9. A inferência em arquivo ajusta a proporção com recorte central, em vez de deformar a imagem.

## Requisitos

- Python 3.12+
- PyTorch 2.16.x
- Pillow, NumPy e pytest

Qt 6.12 LTS é a referência planejada para a futura interface nativa; ainda não faz parte deste commit. As versões de backends nativos serão fixadas quando o núcleo C++ estiver implementado e testado.

## Ambiente de treino

~~~powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements-train.txt
~~~

Aponte o treino para uma pasta de imagens que você tenha direito de usar:

~~~powershell
python -m aiu1.training.train --data-dir "D:\AIU1-Dataset\train" --output-dir "runs\first" --epochs 20
~~~

O carregador reconhece JPEG/JFIF, PNG, WebP e BMP. As imagens são tratadas como referências HR e degradadas durante o treino. Screenshots não são pares HR/LR capturados de um mesmo frame e não são ground truth perfeito.

Para retomar:

~~~powershell
python -m aiu1.training.train --data-dir "D:\AIU1-Dataset\train" --output-dir "runs\first" --resume "runs\first\latest.pt"
~~~

## Inferência em imagem

Depois de existir um checkpoint treinado:

~~~powershell
python -m aiu1.inference.image --checkpoint runs/first/best.pt --input frame.png --output output-1080p.png --mode Qualidade --power Alta
~~~

A inferência em arquivo é uma ferramenta de validação. Ela não captura nem intercepta um jogo.

## Exportação ONNX

~~~powershell
pip install onnx onnxscript
python -m aiu1.inference.export_onnx --checkpoint runs/first/best.pt --output-dir exported
~~~

A exportação gera um grafo para cada combinação de perfil e potência. Cada artefato ainda precisa passar por validação em ONNX Runtime nos providers efetivamente suportados pela máquina.

## Catálogo de materiais

- assets/catalog.json registra caminhos, tamanhos e Git blob SHA dos 22 JFIF e 14 ZIP já presentes na branch base.
- As 22 imagens foram abertas e inspecionadas visualmente. São screenshots de jogos com ambientes naturais, vegetação, terreno, cenas urbanas, movimento e HUDs.
- Os ZIPs são fontes de materiais (casca, folhagem, grama, folhas, solo, madeira, azulejos e cenas Blender conforme os nomes). Os conteúdos internos não são extraídos nem tratados automaticamente como pares de treino.
- Os originais não são alterados.

Para um inventário local com dimensões, SHA-256 e inspeção da tabela central dos ZIPs:

~~~powershell
python tools/index_assets.py --root "Imagens e modelos pra IA" --output assets/local-catalog.json
~~~

A ferramenta apenas lê os recursos; extração de ZIP é deliberadamente explícita e não automática.

## Núcleo nativo Windows

A pasta \`native/\` contém a primeira camada C++20 compilável:
- enumeração DXGI de GPUs AMD/NVIDIA/Intel e tentativa real de criação de dispositivo D3D11;
- enumeração Win32 de janelas candidatas, com título, PID e dimensão cliente;
- perfis fixos e fila limitada que descarta o quadro pendente mais antigo sob pressão;
- CMake e testes CTest.

Compilação com Visual Studio:

~~~powershell
cmake -S native -B build/native -A x64
cmake --build build/native --config Release --parallel
ctest --test-dir build/native -C Release --output-on-failure
.\build\native\Release\aiu1_diagnostics.exe
~~~

Esse diagnóstico não captura a janela nem executa inferência. Windows.Graphics.Capture, Desktop Duplication e integração do modelo ainda estão pendentes.

## Testes

~~~powershell
pip install -r requirements-train.txt
python -m pytest -q
~~~

O CI instala PyTorch CPU no runner Windows e executa os testes do modelo, degradação, dataset e loss.
