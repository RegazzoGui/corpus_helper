import time
import json
import traceback
from typing import List, Dict, Any, Tuple
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from google.genai.errors import APIError

from src import config

# Define schemas for structured JSON output

class Stage1Decision(BaseModel):
    ut: str = Field(description="Identificador UT único do artigo do Web of Science")
    decision: str = Field(description="Deve ser 'EXCLUDE' ou 'PROCEED'")
    reason: str = Field(default="", description="Motivo curto se a decisão for EXCLUDE")

class Stage1Response(BaseModel):
    results: List[Stage1Decision]

class Stage2Decision(BaseModel):
    decision: str = Field(description="Decisão final. Deve ser 'INCLUDE' ou 'EXCLUDE'")
    matched_criteria: List[str] = Field(description="Critérios de inclusão ou exclusão identificados (conforme PR1).")
    justification: str = Field(description="Justificativa resumida baseada nos critérios e no abstract do artigo.")


def get_client() -> genai.Client:
    """Initializes and returns the Gemini client."""
    if not config.GEMINI_API_KEY:
        raise ValueError(
            "Chave de API do Gemini não configurada! Por favor, insira sua chave "
            "no arquivo '.env' na variável GEMINI_API_KEY."
        )
    return genai.Client(api_key=config.GEMINI_API_KEY)


def call_gemini_with_retry(client: genai.Client, model: str, contents: Any, config_obj: Any, max_retries: int = 5) -> Any:
    """Calls Gemini API with exponential backoff in case of 429 / rate limits."""
    backoff = 2
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config_obj
            )
            return response
        except APIError as e:
            # 429 is typical for ResourceExhausted (rate limits)
            if e.code == 429:
                print(f"[Aviso] Limite de requisições atingido. Aguardando {backoff}s antes de tentar novamente... (Tentativa {attempt+1}/{max_retries})")
                time.sleep(backoff)
                backoff *= 2
            else:
                # Other API errors (e.g. 400 Bad Request, 403 Forbidden, 500 Server Error)
                raise e
        except Exception as e:
            raise e
            
    raise Exception(f"Falha ao chamar a API do Gemini após {max_retries} tentativas devido a limites de taxa.")


def run_stage1_batch(client: genai.Client, articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Runs Stage 1 screening for a batch of articles using only Title and Keywords.
    """
    if not articles:
        return []
        
    # Format the batch content
    batch_text = "Lista de artigos para análise:\n\n"
    for i, art in enumerate(articles):
        batch_text += (
            f"--- ARTIGO {i+1} ---\n"
            f"UT: {art['ut']}\n"
            f"Título: {art['title']}\n"
            f"Palavras-chave: {art['author_keywords']}; {art['keywords_plus']}\n"
            f"Ano: {art['year']}\n\n"
        )
        
    system_instruction = (
        "Você é um classificador automático de relevância para revisão sistemática da literatura. "
        "Seu objetivo é analisar o título, palavras-chave e ano de uma lista de artigos e identificar "
        "quais artigos são OBVIAMENTE irrelevantes ao tema e devem ser EXCLUÍDOS (EXCLUDE).\n\n"
        "O tema do estudo é: Questões éticas, diretrizes, dilemas ou regulação na extração (scraping), "
        "compartilhamento, reuso de dados secundários ou de plataformas online (mídias sociais, APIs, etc.).\n\n"
        "Regras de classificação:\n"
        "1. EXCLUDE: O artigo não tem qualquer relação com ética de dados, privacidade de dados, web scraping, "
        "reuso de dados em plataformas online ou APIs. EXCLUA também qualquer artigo cujo foco principal seja o "
        "desenvolvimento, treinamento, aplicação ou ética de Inteligência Artificial (IA), aprendizado de máquina "
        "(machine learning), aprendizado profundo (deep learning), redes neurais, grandes modelos de linguagem (LLMs) "
        "ou modelos generativos.\n"
        "2. PROCEED: O artigo discute ou pode discutir aspectos éticos, privacidade ou reuso de dados secundários, "
        "APIs, scraping ou mídias sociais (desde que o foco NÃO seja IA), ou se você estiver em dúvida. Se houver "
        "qualquer chance de relação com o tema principal de ética de dados (sem foco em IA), classifique como PROCEED "
        "para que o abstract completo seja analisado na Fase 2.\n\n"
        "Você deve retornar estritamente a estrutura JSON definida."
    )
    
    # Configure generation
    gen_config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        response_mime_type="application/json",
        response_schema=Stage1Response,
        temperature=0.1,  # Low temperature for consistency
    )
    
    try:
        response = call_gemini_with_retry(
            client=client,
            model=config.GEMINI_MODEL,
            contents=batch_text,
            config_obj=gen_config
        )
        
        # Parse output
        result_dict = json.loads(response.text)
        return result_dict.get("results", [])
    except Exception as e:
        print(f"[Erro] Falha ao processar lote da Fase 1: {e}")
        # In case of failure, mark all as PROCEED (safest fallback to not lose articles)
        print("Fallback: marcando todos do lote como PROCEED para validação individual.")
        fallback_results = []
        for art in articles:
            fallback_results.append({
                "ut": art['ut'],
                "decision": "PROCEED",
                "reason": "Erro no processamento do lote (fallback PROCEED)"
            })
        return fallback_results


def run_stage2_single(client: genai.Client, article: Dict[str, Any], pr1_criteria: str) -> Dict[str, Any]:
    """
    Runs Stage 2 detailed validation on a single article using the full Abstract and PR1 criteria.
    """
    article_text = (
        f"Título: {article['title']}\n"
        f"Autores: {article['authors']}\n"
        f"Ano: {article['year']}\n"
        f"Revista: {article['journal']}\n"
        f"Palavras-chave: {article['author_keywords']}; {article['keywords_plus']}\n"
        f"Abstract:\n{article['abstract']}"
    )
    
    # Context prompt using PR1 criteria
    system_instruction = (
        f"Você é um especialista encarregado de validar um corpus científico.\n\n"
        f"Siga estritamente os critérios de Inclusão e Exclusão descritos abaixo:\n"
        f"====== CRITÉRIOS (PR1) ======\n"
        f"{pr1_criteria}\n"
        f"=============================\n\n"
        f"Avalie o artigo fornecido e retorne estritamente o formato JSON estruturado."
    )
    
    gen_config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        response_mime_type="application/json",
        response_schema=Stage2Decision,
        temperature=0.1
    )
    
    try:
        response = call_gemini_with_retry(
            client=client,
            model=config.GEMINI_MODEL,
            contents=article_text,
            config_obj=gen_config
        )
        return json.loads(response.text)
    except Exception as e:
        print(f"[Erro] Falha ao processar artigo {article['ut']} na Fase 2: {e}")
        return {
            "decision": "EXCLUDE",
            "matched_criteria": ["Erro técnico"],
            "justification": f"Falha ao chamar API do Gemini para análise do abstract: {str(e)}"
        }
