# Validador de Corpus - Web of Science & Gemini API

Este projeto implementa um pipeline automático em Python para validação e triagem sistemática de artigos científicos extraídos do **Web of Science (WoS)**. O objetivo é identificar quais artigos têm relação com o tema de estudo a partir dos critérios definidos nos prompts, utilizando inteligência artificial com uma estratégia avançada de **economia de tokens**.

---

## 🏗️ Estrutura do Projeto

```text
validacao_corpus/
├── data/                       # Arquivos de dados e saídas
│   ├── wos_*.xls               # Exportações brutas do Web of Science (.xls)
│   ├── validation_checkpoint.csv # Checkpoint temporário para retomar o processo
│   └── validated_corpus.xlsx   # Planilha consolidada final e ordenada
├── prompts/                    # Prompts com os critérios metodológicos
│   ├── PR1 Criterios de Inclusao e Exclusao.txt
│   ├── PR2 Analise do corpus.txt
│   ├── PR3 Analise do corpus.txt
│   └── PR4 Revisao.txt
├── src/                        # Código-fonte do pipeline
│   ├── __init__.py
│   ├── config.py               # Configurações do ambiente e leitura de prompts
│   ├── loader.py               # Leitura do WoS, deduplicação e filtros estritos
│   └── validator.py            # Lógica de chamadas e triagem com Gemini API
├── .env                        # Variáveis de ambiente locais (chaves de API)
├── .env.example                # Exemplo de configuração das variáveis
├── requirements.txt            # Dependências Python do projeto
└── run_validation.py           # Script principal de execução (CLI)
```

---

## ⚡ Estratégia de Economia de Tokens (2 Etapas)

O processamento completo de milhares de artigos diretamente na IA gera custos desnecessários e latência. Este pipeline economiza até **45% ou mais de tokens** através das seguintes camadas de filtragem:

1.  **Filtros Estritos (Sem Custo de Tokens):**
    *   **Deduplicação Inteligente:** Remove duplicados com base em DOIs e normalização de títulos (remoção de caracteres especiais e case-insensitive).
    *   **Filtro por Tipo de Documento:** Exclui automaticamente tudo o que não for classificado como `Article` (ex.: capítulos de livro, editoriais, revisões, etc.).
    *   **Filtro por Ano:** Exclui registros publicados fora do intervalo estabelecido (2020 a 2025).
    *   **Filtro de Abstract Vazio:** Descarta registros que não contêm resumo disponível.
2.  **Fase 1 - Triagem de Títulos/Keywords em Lotes (Custo Baixíssimo):**
    *   Agrupa os artigos em lotes de 25 artigos contendo apenas *Título*, *Ano* e *Keywords* (sem enviar os resumos).
    *   O Gemini avalia quais artigos são **obviamente irrelevantes** (ex.: ensaios clínicos, física pura). Artigos categorizados como `EXCLUDE` são descartados imediatamente. Artigos com potencial relação ou em caso de dúvida são marcados como `PROCEED`.
3.  **Fase 2 - Validação Detalhada do Abstract (Alta Precisão):**
    *   Apenas os artigos aprovados na Fase 1 são enviados individualmente para a IA com o *Abstract* completo.
    *   A IA aplica os critérios de inclusão/exclusão detalhados do prompt `PR1` e gera uma justificativa analítica estruturada.

---

## 🚀 Como Executar o Projeto

### 1. Pré-requisitos
Certifique-se de possuir o Python 3.10+ instalado no seu sistema.

### 2. Configurando o Ambiente Virtual
O pipeline já conta com uma pasta `.venv` local configurada. Caso precise recriá-la ou configurar em outro ambiente:

```bash
# Criar o ambiente virtual
python3 -m venv .venv

# Ativar o ambiente virtual (Linux/macOS)
source .venv/bin/activate

# Instalar as dependências do projeto
pip install -r requirements.txt
```

### 3. Configurando as Credenciais (API Key)
Copie o arquivo `.env.example` para `.env` e adicione sua chave de API do Gemini:

```bash
# No terminal
cp .env.example .env
```

Abra o arquivo `.env` e insira sua chave do Google AI Studio:
```env
GEMINI_API_KEY="AIzaSyYourGeminiApiKeyHere..."
GEMINI_MODEL="gemini-2.5-flash"
```

### 4. Executando o Pipeline

#### 🧪 Rodar um Teste Piloto (Amostra de 5 artigos)
Recomendado para validar as chamadas de API, verificar o tempo de execução e a qualidade das decisões da IA antes de rodar no corpus completo:
```bash
.venv/bin/python run_validation.py --sample 5
```

#### 🏃‍♂️ Rodar a Validação Completa (Todos os artigos)
Para iniciar a triagem de todos os artigos contidos nas bases da pasta `data/`:
```bash
.venv/bin/python run_validation.py
```
*   **Tamanho do lote de triagem (opcional):** É possível alterar o número de artigos avaliados simultaneamente na Fase 1 usando o argumento `--batch-size` (padrão é 25):
    ```bash
    .venv/bin/python run_validation.py --batch-size 30
    ```

---

## 💾 Sistema de Checkpoints e Segurança

O script atualiza o arquivo `data/validation_checkpoint.csv` constantemente durante a execução.
*   Se ocorrer uma interrupção por falta de conexão, queda de energia ou limites de cota da API, **você não perderá o progresso e nem pagará duas vezes pelos mesmos tokens**.
*   Basta executar o mesmo comando novamente e o pipeline continuará a partir do último artigo pendente.

---

## 📊 Planilha de Saída e Ordenação

Ao final do processamento, a planilha consolidada final é salva em `data/validated_corpus.xlsx`. Ela contém todas as colunas originais do Web of Science traduzidas e enriquecidas com as informações da validação:

*   **Decisão (Validação):** `Inclusão`, `Exclusão` ou `Pendente`.
*   **Etapa da Decisão:** `Rule-based`, `Stage 1 (Title/Keywords)` ou `Stage 2 (Abstract)`.
*   **Critérios Mapeados:** Indicação de quais critérios de inclusão/exclusão foram acionados.
*   **Justificativa da Decisão:** Detalhes de escopo gerados pela IA.
*   **Tipo de Documento** e **Citações (Total)**.

**Ordenação:** A planilha final é automaticamente **ordenada de forma decrescente pela quantidade de citações** (`Times Cited, All Databases`), posicionando os estudos de maior relevância científica no topo do seu documento para facilitar a seleção de PDFs que serão importados no seu NotebookLM.
