# AIU1 — núcleo nativo Windows e interface

## Requisitos

- Windows 10 1903 ou posterior.
- Visual Studio 2022 ou posterior com MSVC x64 e Windows SDK.
- Qt 6.8 com Qt Quick e Qt Quick Controls 2 para compilar a interface.
- Microsoft.ML.OnnxRuntime.DirectML 1.24.4 para inferência ONNX nativa. O build sem ONNX também é suportado explicitamente.

## Build com interface

~~~powershell
cmake -S native -B build/native -A x64 -DAIU1_BUILD_GUI=ON
cmake --build build/native --config Release --parallel
ctest --test-dir build/native -C Release --output-on-failure
windeployqt --release --qmldir native/qml build/native/Release/aiu1_app.exe
.\build\native\Release\aiu1_app.exe
~~~

## Build só do diagnóstico (sem Qt)

~~~powershell
cmake -S native -B build/native -A x64 -DAIU1_BUILD_GUI=OFF
cmake --build build/native --config Release --parallel
ctest --test-dir build/native -C Release --output-on-failure
.\build\native\Release\aiu1_diagnostics.exe
~~~

## Habilitar ONNX Runtime + DirectML

Extraia o pacote NuGet oficial Microsoft.ML.OnnxRuntime.DirectML (x64) e passe a pasta do pacote:

~~~powershell
cmake -S native -B build/native -A x64 -DAIU1_BUILD_GUI=ON -DAIU1_ENABLE_ONNXRUNTIME=ON -DAIU1_ORT_ROOT="C:/packages/Microsoft.ML.OnnxRuntime.DirectML.1.24.4"
cmake --build build/native --config Release --parallel
~~~

A definição AIU1_HAS_ONNXRUNTIME é pública no target porque altera a definição da classe usada pelos consumidores. O CI compila esse caminho real, executa testes nativos, cria um pequeno ONNX Identity, valida inferência CPU e tenta DirectML com fallback CPU explícito.

## Validar um modelo

~~~powershell
.\build\native\Release\aiu1_diagnostics.exe --validate-model .\runs\aiu1\onnx\aiu1_Qualidade_Alta.onnx
.\build\native\Release\aiu1_diagnostics.exe --validate-model .\runs\aiu1\onnx\aiu1_Qualidade_Alta.onnx --directml-adapter 0
~~~

## Arquitetura presente

- C++20, DXGI, enumeração de GPUs/adaptadores e catálogo de janelas.
- Windows.Graphics.Capture com frame pool free-threaded e fila limitada de duas imagens pendentes.
- Wrapper ONNX Runtime FP32 NCHW RGB, tentativa DirectML e fallback CPU.
- Qt 6/QML com painel de configuração, diagnóstico, seleção ONNX e inferência sintética de validação.

## Limitações importantes

A captura mantém a textura D3D11 e não faz readback no callback. Porém, o wrapper ONNX usa tensores CPU-backed: o caminho DirectML atual ainda pode transferir dados entre host e GPU. Ainda não estão ligados ao fluxo contínuo o readback/conversão da textura, inferência por frame, swap chain/overlay e apresentação. Não há zero-copy, reconstrução temporal ou benchmark físico na RX 560. A interface é uma prévia de controle e diagnóstico; o botão de processamento contínuo está deliberadamente desativado.

O funcionamento de Windows.Graphics.Capture depende do sistema e do tipo de janela. Jogos protegidos por anti-cheat ou exclusive fullscreen podem limitar a captura. O projeto não injeta código nem usa hooks no processo do jogo.


## Prévia de processamento ao vivo (experimental)

A aplicação agora possui um fluxo contínuo de captura da janela selecionada, readback D3D11 para memória da CPU, redimensionamento RGB, inferência ONNX e publicação periódica do resultado na área de prévia da interface. A fila permanece limitada e o consumidor usa o frame mais recente para evitar acumular latência. A saída é validada como 1920×1080. O painel informa backend, taxa aproximada de frames processados e descartes da fila.

**Limites deste marco:** o fluxo faz readback e conversão na CPU, grava JPEGs para atualizar a prévia Qt e não apresenta o resultado por cima do jogo nem substitui a imagem exibida no monitor. Portanto ainda não é um overlay/upscaler transparente para jogar. Não é GPU-resident/zero-copy, não tem reconstrução temporal e não possui benchmark físico na RX 560. DirectML pode cair para CPU conforme a disponibilidade do driver/adaptador.


## Overlay experimental

O processamento ao vivo agora apresenta o frame reconstruído em uma janela Win32 topmost, sem ativação e configurada para permitir passagem de cliques, posicionada sobre a área cliente da janela capturada. A imagem de prévia do painel é atualizada separadamente em intervalos mais longos; a apresentação do overlay não depende mais de salvar e reler JPEG a cada frame.

O overlay usa uma janela layered e cópia de pixels para o DIB/UpdateLayeredWindow. Isso é um primeiro caminho funcional de apresentação, **não** uma implementação de baixa latência: o custo de cópia/composição pode ser alto e ainda não há sincronização com o compositor ou VRR. Jogos em fullscreen exclusivo, anti-cheat, HDR e algumas configurações multi-monitor podem impedir ou degradar a captura/overlay. Feche o overlay pelo botão Parar antes de mudar a janela alvo.


## Leitura D3D11 não bloqueante

A captura ao vivo usa um anel de três texturas staging D3D11. Cada cópia GPU→staging é marcada com uma query EVENT; a CPU só mapeia o buffer depois que a query confirma a conclusão. Se os três slots estiverem ocupados, o frame novo é descartado em vez de bloquear a thread. Quando mais de um frame fica pronto, os mais antigos são descartados e o mais recente é processado.

Isso remove a chamada de leitura síncrona imediatamente após `CopyResource`, mas **não** transforma o pipeline em zero-copy: a entrada ainda é convertida para RGB/float na CPU e entregue ao ONNX Runtime em memória de CPU. A apresentação continua usando DIB/UpdateLayeredWindow. O desempenho e a latência precisam ser medidos em GPU real; CI valida compilação e comportamento básico, não aceleração DirectML no hardware do usuário.
