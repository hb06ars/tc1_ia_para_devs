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
.
├── cnn_cancer_mama.ipynb
├── requirements.txt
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
python -m pip install -r requirements.txt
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

No navegador, abra `cnn_cancer_mama.ipynb` e execute as células em
ordem com **Run All**. Também é possível usar a extensão Jupyter do VS Code,
selecionando o kernel `.venv`.

O notebook verifica a presença dos dados, associa os recortes JPEG aos CSVs por
meio de `dicom_info.csv`, mostra estatísticas e amostras e treina uma CNN
PyTorch. O treino é feito do zero, sem baixar pesos pré-treinados. As
configurações de tamanho da imagem, batch, épocas, paciência da parada
antecipada e especificidade mínima para escolha do limiar estão no início do
notebook. Em CPU, o treinamento pode levar alguns minutos.

Ao final, depois de executar o treinamento, a seção interativa permite enviar
um recorte de lesão JPEG, PNG ou BMP e visualizar a saída experimental da CNN.
O modelo foi treinado com recortes da lesão: ele não localiza uma lesão em uma
mamografia completa. A imagem é processada pelo Jupyter local; o resultado não
é um diagnóstico nem deve orientar uma decisão médica. Para instalar o novo
componente interativo em um ambiente já criado, execute
`python -m pip install -r requirements.txt` e reinicie o kernel do notebook.
Se o kernel selecionado não tiver `ipywidgets`, a célula final permite informar
o caminho de um recorte de imagem; para habilitar o seletor visual, instale
`ipywidgets` no mesmo ambiente Python usado pelo kernel e reinicie-o.

## Método resumido

- `MALIGNANT` é a classe positiva; `BENIGN` e `BENIGN_WITHOUT_CALLBACK` são
  agrupadas como benignas.
- O modelo usa recortes da lesão, redimensionados para 160 × 160 em escala de
  cinza; as máscaras ROI não são usadas como entrada.
- Os testes oficiais de massas e calcificações são preservados para avaliação
  final. Pacientes que aparecem em qualquer teste oficial são removidos do
  treino. O conjunto de validação é separado do treino por paciente.
- O limiar é definido apenas na validação, buscando maior sensibilidade sujeita
  a uma especificidade mínima configurável. Isso não assegura desempenho igual
  no teste nem segurança clínica.
- São mostradas métricas no nível de lesão e de paciente, além de falsos
  negativos, matrizes de confusão e curvas ROC/precisão-revocação.

## Resultados

Após executar o notebook, os artefatos são gravados automaticamente em
`../../results`, incluindo métricas, pesos do melhor modelo, rastreamento dos
conjuntos, histórico de treinamento e gráficos. A figura
`distribuicao_patologias.png` compara as contagens de registros benignos,
benignos sem retorno e malignos no total e por conjunto oficial; essas contagens
não representam pacientes únicos. O notebook também oferece o envio interativo
de uma imagem após o treino. A pasta é criada pelo notebook.
Os resultados são experimentais e não devem ser interpretados como validação
clínica.

## Referência

AWSAF, *CBIS-DDSM: Breast Cancer Image Dataset*, Kaggle. O uso dos dados deve
respeitar os termos e a licença apresentados na página do dataset.
