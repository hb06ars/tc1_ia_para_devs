# CNN para câncer de mama — CBIS-DDSM

Projeto acadêmico da parte extra de visão computacional do Tech Challenge
POSTECH — Fase 1. O notebook treina uma CNN para classificar recortes de
lesões mamográficas como benignos ou malignos.

> **Aviso:** este projeto é exclusivamente educacional e experimental. Não é
> dispositivo médico e não deve ser usado para diagnóstico, triagem, alta ou
> qualquer decisão clínica. Uma classificação benigna não exclui câncer; o
> modelo não garante a eliminação de falsos negativos. A avaliação e a decisão
> clínica pertencem a profissionais habilitados.

## Estrutura esperada

```text
raiz-do-projeto/
├── data/
│   └── cnn_cancer_de_mama/
│       ├── cnn_cancer_mama.ipynb
│       ├── cnn_requirements.txt
│       └── CNN_README.md
└── cancer_de_mama_imagens/
    ├── csv/
    │   ├── calc_case_description_test_set.csv
    │   ├── calc_case_description_train_set.csv
    │   ├── dicom_info.csv
    │   ├── mass_case_description_test_set.csv
    │   ├── mass_case_description_train_set.csv
    │   └── meta.csv
    └── jpeg/
        └── <UID>/<imagem>.jpg
```

O dataset não é baixado pelo notebook. Mantenha os CSVs e as imagens JPEG nos
caminhos acima. Os dados foram obtidos do [CBIS-DDSM no Kaggle](https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset/data).

## Instalação no Windows usando Git Bash

Instale Python 3.10–3.12 e Git for Windows. Abra o Git Bash na pasta raiz do
projeto (a pasta que contém este README) e execute:

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r data/cnn_cancer_de_mama/cnn_requirements.txt
```

O primeiro comando cria o ambiente `.venv`; só depois dele o comando `source`
consegue ativá-lo. Se você recebeu `No such file or directory`, execute
`python -m venv .venv` na raiz do projeto e tente a ativação novamente.

O comando acima instala a versão CPU do PyTorch. Se quiser usar uma GPU NVIDIA,
instale a versão compatível com seu CUDA seguindo as instruções oficiais do
[PyTorch](https://pytorch.org/get-started/locally/) em vez da linha CPU.

## Iniciar o notebook

Ainda na raiz do projeto e com o ambiente virtual ativado:

```bash
python -m jupyter lab
```

No navegador, abra `data/cnn_cancer_de_mama/cnn_cancer_mama.ipynb` e execute
as células em ordem com **Run All**. Também é possível usar a extensão Jupyter
do VS Code, selecionando o kernel `.venv`.

O notebook verifica a presença dos dados, associa os recortes JPEG aos CSVs por
meio de `dicom_info.csv`, mostra estatísticas e amostras e permite testar
ResNet18 ou DenseNet121 pré-treinadas no ImageNet. A configuração
`MODEL_ARCHITECTURE` no início do notebook seleciona a arquitetura; o padrão
para o novo experimento é `densenet121_transfer`. Para uma comparação justa,
mantenha a mesma divisão por paciente, reinicie o kernel antes de cada execução
e use a AUROC de validação como critério principal, sem escolher o modelo pelo
teste. A primeira execução pode baixar
os pesos pré-treinados. Em CPU, o treinamento pode levar vários minutos.

Ao final, depois de executar o treinamento, a seção interativa permite enviar
um recorte de lesão JPEG, PNG ou BMP e visualizar a saída experimental da CNN.
Os resultados de avaliação, gráficos e tabelas ficam em `results_cnn/`, na
raiz do projeto; essa pasta é ignorada pelo Git. Os arquivos necessários para
inferência são salvos em `executaveis_cnn/cnn_<arquitetura>_transfer.pt` (pesos) e
`executaveis_cnn/cnn_metadata.json` (arquitetura, nome do arquivo, normalização,
tamanho de entrada e limiar selecionado na validação). O backend lê a
arquitetura e o arquivo indicados nos metadados para carregar o modelo e aplicar
o mesmo pré-processamento. Esses arquivos podem ser versionados e não incluem
as imagens de treinamento. A página web do projeto usa os artefatos para
classificar imagens no endpoint `POST /api/predict-image`; inicie-a com `python web.py`
depois de gerar os arquivos. Se atualizar as dependências em um ambiente já
criado, execute
`python -m pip install -r data/cnn_cancer_de_mama/cnn_requirements.txt` e
reinicie o kernel do notebook.

O arquivo `.pt` contém pesos do modelo, não é um executável Windows. O servidor
Python do projeto carrega esses pesos junto à arquitetura definida no backend.
Reinicie o servidor web após treinar um novo modelo para que a aplicação, que
mantém o preditor em cache, carregue os novos artefatos.

O modelo foi treinado com recortes de lesão: ele não localiza uma lesão em uma
mamografia completa. A imagem é processada localmente pela aplicação; o
resultado não é um diagnóstico nem deve orientar uma decisão médica.
Se o kernel selecionado não tiver `ipywidgets`, a célula final permite informar
o caminho de um recorte de imagem; para habilitar o seletor visual, instale
`ipywidgets` no mesmo ambiente Python usado pelo kernel e reinicie-o.

## Método resumido

- `MALIGNANT` é a classe positiva; `BENIGN` e `BENIGN_WITHOUT_CALLBACK` são
  agrupadas como benignas.
- O modelo usa recortes da lesão, redimensionados para 224 × 224; a imagem em
  tons de cinza é replicada em três canais e normalizada com as estatísticas do
  ImageNet. As máscaras ROI não são usadas como entrada.
- Os testes oficiais de massas e calcificações são preservados para avaliação
  final. Pacientes que aparecem em qualquer teste oficial são removidos do
  treino. O conjunto de validação é separado do treino por paciente.
- O limiar é definido apenas na validação como o maior valor que alcança pelo
  menos 95% de sensibilidade para malignidade, no nível de lesão, compatível
  com a classificação de uma imagem por vez na página. Essa meta não garante
  sensibilidade igual no teste nem segurança clínica; pode haver falsos
  negativos e muitos falsos positivos.
- São mostradas métricas no nível de lesão e de paciente, além de falsos
  negativos, matrizes de confusão e curvas ROC/precisão-revocação.

## Resultados

Após executar o notebook, os artefatos de avaliação são gravados em
`results_cnn/`, incluindo métricas, rastreamento dos conjuntos, histórico de
treinamento e gráficos; essa pasta não é versionada. Os pesos e metadados para
uso no site ficam separadamente em `executaveis_cnn/`. A figura
`distribuicao_patologias.png` compara as contagens de registros benignos,
benignos sem retorno e malignos no total e por conjunto oficial; essas contagens
não representam pacientes únicos. O notebook também oferece o envio interativo
de uma imagem após o treino. A pasta é criada pelo notebook.
Os resultados são experimentais e não devem ser interpretados como validação
clínica.

Na divisão registrada, há 2.376 recortes de treino de 1.034 pacientes, 403
recortes de validação de 183 pacientes e 704 recortes de teste de 349 pacientes.
Portanto, não são apenas algumas dezenas de imagens, mas o conjunto de treino
continua relativamente pequeno em número de pacientes para ajustar redes
profundas. Recortes do mesmo paciente também são correlacionados e não equivalem
a novos pacientes independentes.

Os resultados registrados abaixo são da execução anterior com ResNet18; eles
servem como referência para comparar a DenseNet121 pela AUROC de validação, não
como garantia de que outra arquitetura terá melhor resultado. Na execução
registrada, a melhor época foi a 9 (AUROC de validação 0,7789).
O limiar 0,0301 atingiu sensibilidade 0,954 e especificidade 0,183 na
validação. No teste já consultado durante o desenvolvimento, por lesão, a
sensibilidade foi 0,975 (269/276; 7 falsos negativos), especificidade 0,161
(69/428; 359 falsos positivos) e AUROC 0,738. Por paciente, usando máximo
score entre seus recortes, a sensibilidade foi 0,987 (148/150; 2 falsos
negativos), especificidade 0,045 (9/199; 190 falsos positivos) e AUROC 0,718.
A ordenação melhorou frente à execução anterior da CNN do zero no mesmo split,
mas o limiar favorece sensibilidade e mantém muitos falsos positivos. Como o
teste já foi consultado durante o desenvolvimento, estes números são
exploratórios, não uma avaliação independente nem garantia para novos casos.

## Referência

AWSAF, *CBIS-DDSM: Breast Cancer Image Dataset*, Kaggle. O uso dos dados deve
respeitar os termos e a licença apresentados na página do dataset.
