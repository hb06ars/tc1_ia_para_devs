# CNN para câncer de mama — BreaKHis

Este experimento acadêmico usa MobileNetV2 com transfer learning para
classificar imagens histopatológicas do BreaKHis como benignas ou malignas. O
notebook é `cnn_cancer_de_mama.ipynb`; não é o fluxo anterior do CBIS-DDSM.

> **Aviso:** este projeto é exclusivamente educacional e experimental. Não é
> dispositivo médico e não deve ser usado para diagnóstico, triagem, alta ou
> qualquer decisão clínica.

## Dados e estrutura

Obtenha o [conjunto BreaKHis](https://www.kaggle.com/datasets/ambarish/breakhis)
e extraia os arquivos sem alterar sua estrutura:

```text
data/
└── cnn_cancer_de_mama/
    ├── cnn_cancer_de_mama.ipynb
    ├── cnn_requirements.txt
    └── cancer_de_mama_imagens/
        └── BreaKHis_v1/
            └── BreaKHis_v1/
                └── histology_slides/
                    └── archive/
                        ├── Folds.csv
                        └── breast/
                            ├── benign/
                            │   └── .../*.png
                            └── malignant/
                                └── .../*.png
```

O notebook localiza `Folds.csv` e as imagens abaixo de
`cancer_de_mama_imagens/`. Os caminhos indicados no CSV são usados para
encontrar os arquivos; se não corresponderem ao local extraído, o notebook
também procura os PNGs pelo nome. Os dados não são baixados automaticamente e
a pasta de dados é ignorada pelo Git.

## Instalação e execução no Windows

Na raiz do repositório, crie e ative um ambiente virtual e instale as
dependências:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r data\cnn_cancer_de_mama\cnn_requirements.txt
python -m jupyter lab
```

Abra `data/cnn_cancer_de_mama/cnn_cancer_de_mama.ipynb` no Jupyter e execute
as células em ordem. A primeira execução pode baixar os pesos ImageNet
utilizados pela MobileNetV2. O treinamento em CPU pode demorar; para usar GPU,
instale uma compilação de TensorFlow compatível com seu ambiente.

## Método e artefatos

- `B` identifica imagens benignas e `M` imagens malignas. O subtipo, paciente
  e ampliação são extraídos dos nomes dos arquivos.
- A divisão aleatória estratificada é feita por paciente em treino, validação
  e teste. Todas as imagens e ampliações de uma paciente permanecem em uma só
  partição. Os folds originais são usados para enumerar imagens, não como a
  divisão final.
- As imagens são processadas em RGB, redimensionadas para 128 × 128 e
  normalizadas com `MobileNetV2.preprocess_input`. A CNN começa com os pesos
  ImageNet congelados e depois ajusta as últimas camadas.
- O limiar é escolhido na validação pelo maior F1-score. O conjunto de teste
  serve para avaliação após o treinamento e não é usado para selecionar esse
  limiar.
- As métricas são calculadas por imagem; o notebook também agrupa as
  previsões de teste por paciente usando a média dos scores.

O notebook exporta os artefatos de inferência para `executaveis_cnn/` na raiz
do projeto:

```text
executaveis_cnn/
├── breakhis_mobilenetv2.keras
└── cnn_metadata.json
```

O `.keras` contém o modelo treinado, não é um executável Windows. O JSON
identifica a arquitetura, o arquivo do modelo, o tamanho de entrada, a
normalização e o limiar calculado na validação. O arquivo de divisão por
imagem é escrito em `results_cnn/split.csv`; métricas e gráficos são exibidos
nas saídas do notebook. Em ambiente Kaggle, os
artefatos são gravados em `/kaggle/working/`.

O backend web (`python web.py`) carrega esses arquivos para disponibilizar
`POST /api/predict-image`. Reinicie o servidor depois de gerar novos
artefatos; sem o modelo `.keras`, o endpoint de imagem não está disponível. O
Docker instala TensorFlow e copia os artefatos da pasta `executaveis_cnn/`,
portanto reconstrua a imagem após treinar o modelo.

## Uso responsável

O conjunto contém imagens histológicas de tecido, não mamografias ou recortes
radiológicos. Resultados na divisão deste dataset não demonstram
generalização para outras instituições, equipamentos ou populações. O score
do modelo não é uma probabilidade clínica calibrada e não deve orientar
decisões médicas.
