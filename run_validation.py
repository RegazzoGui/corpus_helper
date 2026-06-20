import os
import time
import argparse
import pandas as pd
from typing import List, Dict, Any

from src import config
from src.loader import load_and_preprocess_corpus
from src.validator import get_client, run_stage1_batch, run_stage2_single

def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline de Validação de Corpus com Gemini API")
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        help="Executar o pipeline apenas para uma amostra de N artigos (útil para testes rápidos e dry-run)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=25,
        help="Tamanho do lote de artigos para a triagem de Fase 1"
    )
    return parser.parse_args()


def load_checkpoint(checkpoint_path: str) -> pd.DataFrame:
    """Loads existing checkpoint file if present."""
    if os.path.exists(checkpoint_path):
        try:
            df = pd.read_csv(checkpoint_path)
            print(f"Checkpoint encontrado com {len(df)} registros validados.")
            # Ensure UT is treated as string
            df['ut'] = df['ut'].fillna('').astype(str).str.strip()
            return df
        except Exception as e:
            print(f"[Aviso] Falha ao carregar checkpoint: {e}. Iniciando do zero.")
    return pd.DataFrame()


def save_checkpoint(df_checkpoint: pd.DataFrame, checkpoint_path: str):
    """Saves current state to checkpoint file."""
    try:
        # Create dir if not exists
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        df_checkpoint.to_csv(checkpoint_path, index=False)
    except Exception as e:
        print(f"[Erro] Falha ao salvar checkpoint: {e}")


def main():
    args = parse_args()
    
    # Paths
    data_dir = 'data'
    checkpoint_path = os.path.join(data_dir, 'validation_checkpoint.csv')
    output_path = os.path.join(data_dir, 'validated_corpus.xlsx')
    
    # 1. Load and Preprocess Corpus (Rule-based & Deduplication)
    try:
        df_process, df_excluded_rules = load_and_preprocess_corpus(data_dir, start_year=2020, end_year=2025)
    except Exception as e:
        print(f"[Erro Crítico] Falha ao carregar os dados: {e}")
        return
        
    initial_total = len(df_process) + len(df_excluded_rules)
    
    # If sample is set, restrict the articles to process
    if args.sample > 0:
        print(f"Modo de Amostra ativado: Limitando triagem a apenas os primeiros {args.sample} artigos pendentes.")
        # We only slice the df_process
        df_process = df_process.head(args.sample).copy()
        
    if len(df_process) == 0:
        print("Não há artigos pendentes para validação por IA.")
        return

    # Initialize Gemini Client
    try:
        client = get_client()
        print(f"Conexão com Gemini API estabelecida usando o modelo: {config.GEMINI_MODEL}")
    except Exception as e:
        print(f"[Erro Crítico] Configuração da API falhou: {e}")
        print("Por favor, verifique se a variável GEMINI_API_KEY no arquivo '.env' está preenchida corretamente.")
        return

    # Load prompt criteria PR1
    try:
        pr1_criteria = config.get_pr1()
        print("Prompt de critérios de inclusão/exclusão (PR1) carregado com sucesso.")
    except Exception as e:
        print(f"[Erro Crítico] Falha ao carregar o prompt PR1: {e}")
        return

    # 2. Load Checkpoint
    df_checkpoint = load_checkpoint(checkpoint_path)
    completed_uts = set()
    checkpoint_records = []
    
    if not df_checkpoint.empty:
        # Convert checkpoint rows to list of dicts to preserve
        checkpoint_records = df_checkpoint.to_dict('records')
        completed_uts = set(str(r['ut']) for r in checkpoint_records)
        print(f"Total de UTs puladas (já analisadas): {len(completed_uts)}")

    # Prepare pending articles
    pending_articles = []
    for _, row in df_process.iterrows():
        ut_str = str(row['ut'])
        if ut_str not in completed_uts:
            pending_articles.append(row.to_dict())
            
    print(f"Artigos pendentes para envio à IA nesta execução: {len(pending_articles)}")
    
    # Keep track of counts for token economy estimation
    stage1_skipped_abstracts = 0
    
    if len(pending_articles) > 0:
        # 3. RUN STAGE 1: Title & Keywords batch screening
        print("\n=== INICIANDO FASE 1: Triagem de Títulos/Keywords em Lotes ===")
        stage1_results = {}
        
        # Batching pending articles
        batches = [pending_articles[i:i + args.batch_size] for i in range(0, len(pending_articles), args.batch_size)]
        
        for batch_idx, batch in enumerate(batches):
            print(f"Processando lote {batch_idx + 1}/{len(batches)} (Tamanho: {len(batch)})...")
            batch_decisions = run_stage1_batch(client, batch)
            
            # Map results by UT
            for dec in batch_decisions:
                ut = dec.get('ut')
                stage1_results[ut] = {
                    'decision': dec.get('decision', 'PROCEED'),
                    'reason': dec.get('reason', '')
                }
            
            # Print a progress indicator
            print(f"Lote {batch_idx + 1} concluído.")
            
        # Separate articles based on Stage 1 decisions
        articles_to_stage2 = []
        
        for art in pending_articles:
            ut = art['ut']
            stage1_dec = stage1_results.get(ut, {'decision': 'PROCEED', 'reason': ''})
            
            if stage1_dec['decision'] == 'EXCLUDE':
                # Excluded immediately in Stage 1
                art['decision'] = 'Exclusão'
                art['validation_stage'] = 'Stage 1 (Title/Keywords)'
                art['justification'] = f"Excluído na triagem de título: {stage1_dec['reason']}"
                art['matched_criteria'] = "Filtro inicial por título/palavras-chave"
                
                # Append to checkpoint
                checkpoint_records.append(art)
                completed_uts.add(ut)
                stage1_skipped_abstracts += 1
            else:
                # Proceed to Stage 2
                articles_to_stage2.append(art)
                
        # Save checkpoint after Stage 1 exclusions
        save_checkpoint(pd.DataFrame(checkpoint_records), checkpoint_path)
        print(f"Fase 1 Concluída. Artigos excluídos diretamente: {stage1_skipped_abstracts}. Artigos avançados para Fase 2: {len(articles_to_stage2)}")
        
        # 4. RUN STAGE 2: Abstract validation (Individual review)
        if len(articles_to_stage2) > 0:
            print("\n=== INICIANDO FASE 2: Validação Detalhada do Abstract ===")
            for idx, art in enumerate(articles_to_stage2):
                ut = art['ut']
                print(f"Analisando artigo {idx + 1}/{len(articles_to_stage2)}: '{art['title'][:60]}...'")
                
                # Call Gemini for detailed review
                response = run_stage2_single(client, art, pr1_criteria)
                
                # Update article info
                art['decision'] = "Inclusão" if response.get('decision') == 'INCLUDE' else "Exclusão"
                art['validation_stage'] = 'Stage 2 (Abstract)'
                art['justification'] = response.get('justification', 'Sem justificativa.')
                art['matched_criteria'] = ", ".join(response.get('matched_criteria', []))
                
                # Append to checkpoint and save
                checkpoint_records.append(art)
                completed_uts.add(ut)
                save_checkpoint(pd.DataFrame(checkpoint_records), checkpoint_path)
                
                # Short delay to be respectful of rate limits
                time.sleep(0.5)
                
            print("Fase 2 Concluída.")
    else:
        print("\nTodos os artigos pendentes já foram processados na rodada anterior.")

    # 5. Consolidate everything
    print("\nConsolidando resultados finais...")
    
    # Reload final checkpoint representing all processed items
    df_processed = load_checkpoint(checkpoint_path)
    
    # Remove these articles from process dataframe (if they are now fully processed)
    # Combine processed items and items excluded by rules
    final_dfs = []
    if not df_processed.empty:
        final_dfs.append(df_processed)
        
    # We need to make sure we add the articles in df_process that were NOT in the checkpoint 
    # (if the user ran a subset/sample, we still have pending items, let's keep them as pending)
    processed_uts = set(df_processed['ut'].tolist()) if not df_processed.empty else set()
    
    df_pending_remaining = df_process[~df_process['ut'].isin(processed_uts)].copy()
    if not df_pending_remaining.empty:
        df_pending_remaining['decision'] = 'Pendente'
        df_pending_remaining['validation_stage'] = 'Pendente'
        final_dfs.append(df_pending_remaining)
        
    if not df_excluded_rules.empty:
        final_dfs.append(df_excluded_rules)
        
    df_consolidated = pd.concat(final_dfs, ignore_index=True)
    
    # Clean temporary column 'clean_title' if present
    if 'clean_title' in df_consolidated.columns:
        df_consolidated = df_consolidated.drop(columns=['clean_title'])
        
    # Sort by times_cited descending (highest citations first)
    if 'times_cited' in df_consolidated.columns:
        df_consolidated = df_consolidated.sort_values(by='times_cited', ascending=False)
        
    # Save to Excel
    try:
        # Reorder columns for nice presentation
        col_order = [
            'title', 'authors', 'year', 'journal', 'doi', 'ut', 
            'document_type', 'times_cited',
            'decision', 'validation_stage', 'matched_criteria', 'justification',
            'author_keywords', 'keywords_plus', 'abstract', 'original_file'
        ]
        # Keep only columns that exist
        existing_cols = [c for c in col_order if c in df_consolidated.columns]
        df_consolidated = df_consolidated[existing_cols]
        
        # Translate column headers to Portuguese for final output
        headers_pt = {
            'title': 'Título',
            'authors': 'Autores',
            'year': 'Ano',
            'journal': 'Revista',
            'doi': 'DOI',
            'ut': 'WoS UT ID',
            'document_type': 'Tipo de Documento',
            'times_cited': 'Citações (Total)',
            'decision': 'Decisão (Validação)',
            'validation_stage': 'Etapa da Decisão',
            'matched_criteria': 'Critérios Mapeados',
            'justification': 'Justificativa da Decisão',
            'author_keywords': 'Palavras-chave Autor',
            'keywords_plus': 'Keywords Plus',
            'abstract': 'Abstract',
            'original_file': 'Arquivo de Origem'
        }
        df_final_output = df_consolidated.rename(columns=headers_pt)
        df_final_output.to_excel(output_path, index=False)
        print(f"\n[Sucesso] Resultados salvos em: {output_path}")
    except Exception as e:
        print(f"[Erro] Falha ao exportar planilha consolidada: {e}")
        traceback.print_exc()
        
    # Print metrics summary
    print("\n" + "="*50)
    print("RESUMO DA VALIDAÇÃO DO CORPUS")
    print("="*50)
    print(f"Total de registros carregados inicialmente: {initial_total}")
    print(f"Deduplicados ou Excluídos por Regras (Ano/Sem abstract): {len(df_excluded_rules)}")
    
    decisions = df_consolidated['decision'].value_counts()
    print(f"Decisões finais no arquivo:")
    for dec_val, count in decisions.items():
        print(f"  - {dec_val}: {count}")
        
    stages = df_consolidated['validation_stage'].value_counts()
    print(f"Detalhamento por etapa:")
    for stage_val, count in stages.items():
        print(f"  - {stage_val}: {count}")
        
    # Calculate Token Economy
    # abstracts that did NOT have to go to Gemini
    total_rule_excl = len(df_excluded_rules)
    
    # We find how many in checkpoint are Stage 1 excluded
    st1_excl = len(df_processed[df_processed['validation_stage'] == 'Stage 1 (Title/Keywords)']) if not df_processed.empty else 0
    total_saved = total_rule_excl + st1_excl
    percent_saved = (total_saved / initial_total) * 100 if initial_total > 0 else 0
    
    print("\nESTATÍSTICA DE ECONOMIA DE TOKENS:")
    print(f"  - Abstracts poupados de análise via IA (Regras rápidas): {total_rule_excl}")
    print(f"  - Abstracts poupados na Fase 1 (Triagem rápida): {st1_excl}")
    print(f"  - Total de abstracts NÃO enviados para a API: {total_saved} de {initial_total} ({percent_saved:.2f}% de economia de tokens)")
    print("="*50)

if __name__ == "__main__":
    main()
