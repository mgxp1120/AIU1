import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs

ApplicationWindow {
    id: root
    width: 1240
    height: 820
    minimumWidth: 980
    minimumHeight: 700
    visible: true
    title: "AIU1 · Neural Upscaler"
    color: "#0b1019"

    FileDialog {
        id: modelPicker
        title: "Selecionar modelo ONNX"
        nameFilters: ["Modelos ONNX (*.onnx)"]
        fileMode: FileDialog.OpenFile
        onAccepted: aiu1.modelPath = selectedFile.toLocalFile()
    }

    FileDialog {
        id: previewPicker
        title: "Selecionar imagem para reconstrução"
        nameFilters: ["Imagens (*.png *.jpg *.jpeg *.bmp *.webp)"]
        fileMode: FileDialog.OpenFile
        onAccepted: aiu1.previewInputPath = selectedFile.toLocalFile()
    }

    header: Rectangle {
        height: 76
        color: "#101827"
        border.color: "#243249"
        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 28
            anchors.rightMargin: 28
            spacing: 15
            Rectangle {
                width: 42; height: 42; radius: 12; color: "#2c6df2"
                Text { anchors.centerIn: parent; text: "A"; color: "white"; font.pixelSize: 25; font.bold: true }
            }
            ColumnLayout {
                spacing: 0
                Text { text: "AIU1"; color: "#f2f6ff"; font.pixelSize: 24; font.bold: true }
                Text { text: "NEURAL UPSCALER"; color: "#8292ad"; font.pixelSize: 10; font.letterSpacing: 2 }
            }
            Item { Layout.fillWidth: true }
            Rectangle {
                radius: 8; color: "#1c2b44"; border.color: "#38547d"
                implicitWidth: 138; implicitHeight: 30
                Text { anchors.centerIn: parent; text: "BUILD DE TESTE"; color: "#c6d5ed"; font.pixelSize: 10; font.bold: true }
            }
        }
    }

    ScrollView {
        anchors.fill: parent
        anchors.margins: 22
        clip: true
        ColumnLayout {
            width: parent.width
            spacing: 15

            RowLayout {
                Layout.fillWidth: true
                ColumnLayout {
                    spacing: 3
                    Text { text: "Painel de controle"; color: "#f2f6ff"; font.pixelSize: 25; font.bold: true }
                    Text { text: "Configure os perfis, diagnostique o hardware e valide o modelo."; color: "#92a1b8"; font.pixelSize: 12 }
                }
                Item { Layout.fillWidth: true }
                Button {
                    text: "Atualizar diagnóstico"
                    onClicked: aiu1.refreshDiagnostics()
                    background: Rectangle { radius: 9; color: "#17243a"; border.color: "#2f4b73" }
                    contentItem: Text { text: parent.text; color: "#dce8fb"; font.pixelSize: 11; horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter }
                }
            }

            GridLayout {
                Layout.fillWidth: true
                columns: root.width < 1120 ? 1 : 2
                columnSpacing: 15
                rowSpacing: 15

                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: 250
                    radius: 14; color: "#121b2a"; border.color: "#26374f"
                    ColumnLayout {
                        anchors.fill: parent; anchors.margins: 18; spacing: 10
                        RowLayout {
                            Text { text: "01"; color: "#4f8cff"; font.pixelSize: 11; font.bold: true }
                            Text { text: "Jogo e perfil"; color: "#f0f5ff"; font.pixelSize: 16; font.bold: true }
                            Item { Layout.fillWidth: true }
                            Text { text: "CONFIGURAÇÃO"; color: "#7d91af"; font.pixelSize: 9; font.letterSpacing: 1.3 }
                        }
                        Text { text: "Janela candidata"; color: "#91a2bb"; font.pixelSize: 11 }
                        ComboBox {
                            Layout.fillWidth: true; model: aiu1.targetWindows; currentIndex: aiu1.selectedTargetIndex
                            onActivated: aiu1.selectedTargetIndex = currentIndex
                            background: Rectangle { radius: 8; color: "#0d1522"; border.color: "#2b3d56" }
                            contentItem: Text { leftPadding: 10; text: parent.displayText; color: "#dce7f7"; verticalAlignment: Text.AlignVCenter; elide: Text.ElideRight; font.pixelSize: 11 }
                        }
                        RowLayout {
                            Layout.fillWidth: true
                            ColumnLayout {
                                Layout.fillWidth: true; spacing: 5
                                Text { text: "Resolução"; color: "#91a2bb"; font.pixelSize: 11 }
                                ComboBox {
                                    Layout.fillWidth: true; model: aiu1.resolutionModes
                                    currentIndex: Math.max(0, aiu1.resolutionModes.indexOf(aiu1.selectedResolution))
                                    onActivated: aiu1.selectedResolution = currentText
                                    background: Rectangle { radius: 8; color: "#0d1522"; border.color: "#2b3d56" }
                                    contentItem: Text { leftPadding: 10; text: parent.displayText; color: "#dce7f7"; verticalAlignment: Text.AlignVCenter; font.pixelSize: 11 }
                                }
                            }
                            ColumnLayout {
                                Layout.fillWidth: true; spacing: 5
                                Text { text: "Potência IA"; color: "#91a2bb"; font.pixelSize: 11 }
                                ComboBox {
                                    Layout.fillWidth: true; model: aiu1.powerLevels
                                    currentIndex: Math.max(0, aiu1.powerLevels.indexOf(aiu1.selectedPower))
                                    onActivated: aiu1.selectedPower = currentText
                                    background: Rectangle { radius: 8; color: "#0d1522"; border.color: "#2b3d56" }
                                    contentItem: Text { leftPadding: 10; text: parent.displayText; color: "#dce7f7"; verticalAlignment: Text.AlignVCenter; font.pixelSize: 11 }
                                }
                            }
                        }
                        Rectangle {
                            Layout.fillWidth: true; height: 40; radius: 8
                            color: "#241f1b"; border.color: "#59432b"
                            RowLayout {
                                anchors.fill: parent; anchors.leftMargin: 10; spacing: 8
                                Rectangle { width: 6; height: 6; radius: 3; color: "#e7ad55" }
                                Text { Layout.fillWidth: true; text: aiu1.captureStatus; color: "#d8bc95"; font.pixelSize: 10; wrapMode: Text.WordWrap }
                            }
                        }
                        Button {
                            Layout.fillWidth: true
                            enabled: aiu1.captureIntegrated && (aiu1.liveRunning || aiu1.modelValidated)
                            text: aiu1.liveRunning ? "Parar processamento ao vivo" : "Iniciar processamento ao vivo"
                            onClicked: aiu1.liveRunning ? aiu1.stopLiveProcessing() : aiu1.startLiveProcessing()
                            background: Rectangle { radius: 8; color: parent.enabled ? (aiu1.liveRunning ? "#8a3f42" : "#2866dd") : "#25344c" }
                            contentItem: Text { text: parent.text; color: parent.enabled ? "white" : "#7789a3"; font.bold: true; font.pixelSize: 11; horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter }
                        }
                    }
                }

                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: 250
                    radius: 14; color: "#121b2a"; border.color: "#26374f"
                    ColumnLayout {
                        anchors.fill: parent; anchors.margins: 18; spacing: 10
                        RowLayout {
                            Text { text: "02"; color: "#4f8cff"; font.pixelSize: 11; font.bold: true }
                            Text { text: "Hardware e runtime"; color: "#f0f5ff"; font.pixelSize: 16; font.bold: true }
                        }
                        Text { text: "Adaptadores gráficos"; color: "#91a2bb"; font.pixelSize: 11 }
                        Rectangle {
                            Layout.fillWidth: true; Layout.fillHeight: true; radius: 8
                            color: "#0d1522"; border.color: "#26374f"
                            Text {
                                anchors.fill: parent; anchors.margins: 12
                                text: aiu1.gpuSummary; color: "#c6d5e9"; font.pixelSize: 11
                                wrapMode: Text.WordWrap; verticalAlignment: Text.AlignVCenter
                            }
                        }
                        Text { Layout.fillWidth: true; text: aiu1.runtimeStatus; color: "#8fa4c2"; font.pixelSize: 10; wrapMode: Text.WordWrap }
                    }
                }

                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: 285
                    radius: 14; color: "#121b2a"; border.color: "#26374f"
                    ColumnLayout {
                        anchors.fill: parent; anchors.margins: 18; spacing: 9
                        RowLayout {
                            Text { text: "03"; color: "#4f8cff"; font.pixelSize: 11; font.bold: true }
                            Text { text: "Modelo neural ONNX"; color: "#f0f5ff"; font.pixelSize: 16; font.bold: true }
                        }
                        Text { text: "Modelo compatível detectado automaticamente na pasta models. A seleção manual continua disponível como alternativa."; color: "#91a2bb"; font.pixelSize: 10; wrapMode: Text.WordWrap; Layout.fillWidth: true }
                        RowLayout {
                            Layout.fillWidth: true; spacing: 7
                            TextField {
                                Layout.fillWidth: true
                                placeholderText: "Selecione um modelo .onnx"
                                text: aiu1.modelPath
                                onTextEdited: aiu1.modelPath = text
                                color: "#e2ebfa"
                                background: Rectangle { radius: 8; color: "#0d1522"; border.color: "#2b3d56" }
                            }
                            Button {
                                text: "Procurar"; onClicked: modelPicker.open()
                                background: Rectangle { radius: 8; color: "#1a2a43"; border.color: "#314967" }
                                contentItem: Text { text: parent.text; color: "#dce8fb"; font.pixelSize: 11 }
                            }
                        }
                        RowLayout {
                            Layout.fillWidth: true
                            ColumnLayout {
                                Layout.fillWidth: true; spacing: 5
                                Text { text: "Backend"; color: "#91a2bb"; font.pixelSize: 11 }
                                ComboBox {
                                    Layout.fillWidth: true; model: aiu1.backendOptions
                                    currentIndex: Math.max(0, aiu1.backendOptions.indexOf(aiu1.selectedBackend))
                                    onActivated: aiu1.selectedBackend = currentText
                                    background: Rectangle { radius: 8; color: "#0d1522"; border.color: "#2b3d56" }
                                    contentItem: Text { leftPadding: 9; text: parent.displayText; color: "#dce7f7"; verticalAlignment: Text.AlignVCenter; font.pixelSize: 11 }
                                }
                            }
                            ColumnLayout {
                                Layout.fillWidth: true; spacing: 5
                                Text { text: "Adaptador DirectML"; color: "#91a2bb"; font.pixelSize: 11 }
                                ComboBox {
                                    Layout.fillWidth: true; model: aiu1.gpuAdapters; currentIndex: aiu1.selectedAdapterIndex
                                    onActivated: aiu1.selectedAdapterIndex = currentIndex
                                    enabled: aiu1.gpuAdapters.length > 0 && aiu1.selectedBackend === "DirectML"
                                    background: Rectangle { radius: 8; color: "#0d1522"; border.color: "#2b3d56" }
                                    contentItem: Text { leftPadding: 9; text: parent.displayText; color: "#dce7f7"; verticalAlignment: Text.AlignVCenter; elide: Text.ElideRight; font.pixelSize: 10 }
                                }
                            }
                        }
                        Button {
                            Layout.fillWidth: true
                            text: "Validar modelo e executar inferência de teste"
                            onClicked: aiu1.validateModel()
                            background: Rectangle { radius: 8; color: "#2866dd" }
                            contentItem: Text { text: parent.text; color: "white"; font.bold: true; font.pixelSize: 10; horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter }
                        }
                        Text { Layout.fillWidth: true; text: aiu1.modelStatus; color: aiu1.modelValidated ? "#86d8b2" : "#a0aec3"; font.pixelSize: 10; wrapMode: Text.WordWrap }
                    }
                }

                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: 315
                    radius: 14; color: "#121b2a"; border.color: "#26374f"
                    ColumnLayout {
                        anchors.fill: parent; anchors.margins: 18; spacing: 9
                        RowLayout {
                            Text { text: "04"; color: "#4f8cff"; font.pixelSize: 11; font.bold: true }
                            Text { text: "Preview de reconstrução"; color: "#f0f5ff"; font.pixelSize: 16; font.bold: true }
                        }
                        RowLayout {
                            Layout.fillWidth: true; spacing: 7
                            TextField {
                                Layout.fillWidth: true
                                placeholderText: "Escolha uma imagem PNG/JPG"
                                text: aiu1.previewInputPath
                                onTextEdited: aiu1.previewInputPath = text
                                color: "#e2ebfa"
                                background: Rectangle { radius: 8; color: "#0d1522"; border.color: "#2b3d56" }
                            }
                            Button {
                                text: "Abrir"; onClicked: previewPicker.open()
                                background: Rectangle { radius: 8; color: "#1a2a43"; border.color: "#314967" }
                                contentItem: Text { text: parent.text; color: "#dce8fb"; font.pixelSize: 11 }
                            }
                        }
                        Button {
                            Layout.fillWidth: true
                            enabled: aiu1.modelValidated && aiu1.previewInputPath.length > 0
                            text: "Reconstruir imagem com o modelo selecionado"
                            onClicked: aiu1.runStillPreview()
                            background: Rectangle { radius: 8; color: enabled ? "#2866dd" : "#25344c" }
                            contentItem: Text { text: parent.text; color: enabled ? "white" : "#7789a3"; font.bold: true; font.pixelSize: 10; horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter }
                        }
                        Text {
                            Layout.fillWidth: true
                            text: aiu1.previewStatus
                            color: aiu1.previewImageUrl.length > 0 ? "#86d8b2" : "#a0aec3"
                            font.pixelSize: 10; wrapMode: Text.WordWrap
                        }
                        RowLayout {
                            Layout.fillWidth: true; Layout.fillHeight: true; spacing: 8
                            Rectangle {
                                Layout.fillWidth: true; Layout.fillHeight: true; radius: 8
                                color: "#0d1522"; border.color: "#26374f"; clip: true
                                ColumnLayout {
                                    anchors.fill: parent; anchors.margins: 5; spacing: 4
                                    Text { text: "ENTRADA"; color: "#7f94b1"; font.pixelSize: 9; font.bold: true }
                                    Image {
                                        Layout.fillWidth: true; Layout.fillHeight: true
                                        source: aiu1.previewInputUrl
                                        fillMode: Image.PreserveAspectFit
                                        asynchronous: true
                                    }
                                }
                                Text {
                                    anchors.centerIn: parent
                                    visible: aiu1.previewInputUrl.length === 0
                                    text: "Sem imagem"
                                    color: "#667993"; font.pixelSize: 10
                                }
                            }
                            Rectangle {
                                Layout.fillWidth: true; Layout.fillHeight: true; radius: 8
                                color: "#0d1522"; border.color: "#26374f"; clip: true
                                ColumnLayout {
                                    anchors.fill: parent; anchors.margins: 5; spacing: 4
                                    Text { text: aiu1.liveRunning ? "SAÍDA AO VIVO" : "RECONSTRUÍDA"; color: "#7f94b1"; font.pixelSize: 9; font.bold: true }
                                    Image {
                                        Layout.fillWidth: true; Layout.fillHeight: true
                                        source: aiu1.previewImageUrl
                                        fillMode: Image.PreserveAspectFit
                                        asynchronous: true
                                    }
                                }
                                Text {
                                    anchors.centerIn: parent
                                    visible: aiu1.previewImageUrl.length === 0
                                    text: "Sem saída"
                                    color: "#667993"; font.pixelSize: 10
                                }
                            }
                        }
                    }
                }

                Rectangle {
                    Layout.fillWidth: true; Layout.preferredHeight: 285
                    radius: 14; color: "#121b2a"; border.color: "#26374f"
                    ColumnLayout {
                        anchors.fill: parent; anchors.margins: 18; spacing: 9
                        RowLayout {
                            Text { text: "05"; color: "#4f8cff"; font.pixelSize: 11; font.bold: true }
                            Text { text: "Dataset e treino"; color: "#f0f5ff"; font.pixelSize: 16; font.bold: true }
                        }
                        Text { text: "Pasta do dataset local"; color: "#91a2bb"; font.pixelSize: 11 }
                        TextField {
                            Layout.fillWidth: true; text: aiu1.datasetPath
                            onTextEdited: aiu1.datasetPath = text
                            color: "#e2ebfa"
                            background: Rectangle { radius: 8; color: "#0d1522"; border.color: "#2b3d56" }
                        }
                        Button {
                            text: "Abrir pasta do dataset"; onClicked: aiu1.openDatasetFolder()
                            background: Rectangle { radius: 8; color: "#1a2a43"; border.color: "#314967" }
                            contentItem: Text { text: parent.text; color: "#dce8fb"; font.pixelSize: 11; horizontalAlignment: Text.AlignHCenter }
                        }
                        Rectangle {
                            Layout.fillWidth: true; Layout.fillHeight: true; radius: 8
                            color: "#0e1928"; border.color: "#20344e"
                            Text {
                                anchors.fill: parent; anchors.margins: 10
                                text: "Preparação local:\npython tools/prepare_training_data.py --assets-root \"Imagens e modelos pra IA\" --output datasets/aiu1\n\nTreino inicial:\npython -m aiu1.training.train --data-dir datasets/aiu1 --output-dir runs/aiu1 --device cpu"
                                color: "#9db4d3"; font.family: "Consolas"; font.pixelSize: 9; wrapMode: Text.WordWrap
                            }
                        }
                    }
                }
            }

            Rectangle {
                Layout.fillWidth: true; height: 42; radius: 8
                color: "#111a28"; border.color: "#25364d"
                RowLayout {
                    anchors.fill: parent; anchors.leftMargin: 13; anchors.rightMargin: 13; spacing: 8
                    Rectangle { width: 6; height: 6; radius: 3; color: "#e3b35e" }
                    Text {
                        Layout.fillWidth: true
                        text: "SAÍDA AO VIVO · frames capturados são processados por ONNX e exibidos nesta prévia; a imagem do jogo não é substituída por overlay."
                        color: "#9eafc7"; font.pixelSize: 10; elide: Text.ElideRight
                    }
                }
            }
        }
    }
}
