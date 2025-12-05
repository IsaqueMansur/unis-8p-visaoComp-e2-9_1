Detector de Movimento de Mão — hand_motion_detector_pro.py

Este projeto detecta o movimento de aproximação e afastamento da mão usando visão computacional.
Ele combina análise de área da mão, correlação de movimento (optical flow denso) e segmentação por cor de pele para aumentar a robustez da detecção.

Funcionalidades

Detecta se a mão está aproximando ou afastando da câmera.

Utiliza:

Variação de área do contorno principal

Optical Flow denso (Farnebäck)

Segmentação por cor de pele (HSV)

Interface simples com janela exibindo o vídeo processado.

Código totalmente em português.

Estrutura do Projeto
hand_motion_detector_pro.py
requirements.txt
README.md

Instalação

1. Criar ambiente virtual (opcional)
   python -m venv venv
   source venv/bin/activate # Linux/Mac
   venv\Scripts\activate # Windows

2. Instalar dependências
   pip install -r requirements.txt

Como Executar
python hand_motion_detector_pro.py

A câmera será aberta automaticamente, exibindo uma janela com o vídeo processado.

Requisitos

Python 3.8+

Webcam funcional

Dependências (já no requirements.txt):

opencv-python

numpy

Como Funciona

O sistema combina três estratégias:

1. Variação de Área

Analisa o aumento ou diminuição do contorno principal da mão.

2. Optical Flow Denso

Calcula o fluxo médio dos vetores de movimento no quadro.

3. Segmentação por Cor de Pele (HSV)

Filtra apenas a região da mão para reduzir ruído do fundo.

A fusão dessas informações melhora a precisão da detecção de direção.

Saída

A janela exibirá:

Vetores de movimento do optical flow

Contorno da mão detectada

Texto indicando:

Aproximando

Afastando

Estável

Nenhuma mão detectada

Testes Recomendados

Aproximar a mão da câmera: deve indicar "Aproximando".

Afastar a mão da câmera: deve indicar "Afastando".

Manter a mão parada: deve indicar "Estável".

Ajuste de iluminação pode ser necessário dependendo do ambiente.

Possíveis Melhorias

Ajuste automático de thresholds de pele

Integração com MediaPipe Hands

Exportação de dados de movimento via API

Suporte a múltiplas mãos
