import os
import glob
import re
import pandas as pd

def load_and_preprocess_corpus(data_dir: str, start_year: int = 2020, end_year: int = 2025):
    """
    Loads all .xls files from the data directory, concatenates them,
    performs deduplication by title/DOI, and runs initial rule-based filters.
    
    Returns:
        df_process (pd.DataFrame): Articles that need LLM validation.
        df_excluded (pd.DataFrame): Articles excluded via rules (no abstract, wrong year, duplicates).
    """
    xls_files = glob.glob(os.path.join(data_dir, '*.xls'))
    if not xls_files:
        raise FileNotFoundError(f"No XLS files found in directory: {data_dir}")
        
    dfs = []
    required_cols = {
        'Article Title': 'title',
        'Abstract': 'abstract',
        'Publication Year': 'year',
        'Author Keywords': 'author_keywords',
        'Keywords Plus': 'keywords_plus',
        'DOI': 'doi',
        'Authors': 'authors',
        'Source Title': 'journal',
        'UT (Unique WOS ID)': 'ut',
        'Document Type': 'document_type',
        'Times Cited, All Databases': 'times_cited'
    }
    
    print(f"Reading {len(xls_files)} files...")
    for file_path in sorted(xls_files):
        try:
            # Read all columns
            df = pd.read_excel(file_path)
            # Standardize column names (strip whitespace)
            df.columns = [c.strip() for c in df.columns]
            
            # Map required columns, use None if not found
            mapped_df = pd.DataFrame()
            for wos_col, target_col in required_cols.items():
                if wos_col in df.columns:
                    mapped_df[target_col] = df[wos_col]
                else:
                    mapped_df[target_col] = None
            
            mapped_df['original_file'] = os.path.basename(file_path)
            dfs.append(mapped_df)
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            
    if not dfs:
        raise ValueError("No data could be loaded from the files.")
        
    df_all = pd.concat(dfs, ignore_index=True)
    total_raw = len(df_all)
    print(f"Total raw records loaded: {total_raw}")
    
    # Fill NA values
    df_all['title'] = df_all['title'].fillna('').astype(str).str.strip()
    df_all['abstract'] = df_all['abstract'].fillna('').astype(str).str.strip()
    df_all['doi'] = df_all['doi'].fillna('').astype(str).str.strip()
    df_all['ut'] = df_all['ut'].fillna('').astype(str).str.strip()
    df_all['author_keywords'] = df_all['author_keywords'].fillna('').astype(str)
    df_all['keywords_plus'] = df_all['keywords_plus'].fillna('').astype(str)
    df_all['document_type'] = df_all['document_type'].fillna('').astype(str).str.strip()
    df_all['times_cited'] = pd.to_numeric(df_all['times_cited'], errors='coerce').fillna(0).astype(int)
    
    # Initialize output status columns
    df_all['decision'] = ""
    df_all['matched_criteria'] = ""
    df_all['justification'] = ""
    df_all['validation_stage'] = "Pending"
    
    # 1. Check for Duplicate UT (WoS Unique ID)
    # If UT is duplicate, it is an exact duplicate of the record
    df_all = df_all.reset_index(drop=True)
    
    # We will identify duplicates by a cleaned title key: only lowercase alphanumeric characters
    def clean_title_str(t):
        return re.sub(r'[^a-z0-9]', '', t.lower())
    
    df_all['clean_title'] = df_all['title'].apply(clean_title_str)
    
    # Keep track of indices that are duplicates
    duplicate_indices = set()
    seen_titles = {}
    seen_dois = {}
    
    for idx, row in df_all.iterrows():
        t_clean = row['clean_title']
        doi = row['doi']
        ut = row['ut']
        
        # Check duplicate by clean title
        if t_clean and t_clean in seen_titles:
            duplicate_indices.add(idx)
            df_all.at[idx, 'decision'] = "Exclusão"
            df_all.at[idx, 'validation_stage'] = "Rule-based"
            df_all.at[idx, 'justification'] = f"Artigo duplicado (mesmo título que {seen_titles[t_clean]})"
            df_all.at[idx, 'matched_criteria'] = "Artigos duplicados"
            continue
        
        # Check duplicate by DOI
        if doi and doi in seen_dois:
            duplicate_indices.add(idx)
            df_all.at[idx, 'decision'] = "Exclusão"
            df_all.at[idx, 'validation_stage'] = "Rule-based"
            df_all.at[idx, 'justification'] = f"Artigo duplicado (mesmo DOI que {seen_dois[doi]})"
            df_all.at[idx, 'matched_criteria'] = "Artigos duplicados"
            continue
            
        if t_clean:
            seen_titles[t_clean] = ut or f"index {idx}"
        if doi:
            seen_dois[doi] = ut or f"index {idx}"

    # 2. Apply Rule-based exclusions for non-duplicates
    for idx, row in df_all.iterrows():
        if idx in duplicate_indices:
            continue
            
        # Check if Document Type is not Article
        if row['document_type'].lower() != 'article':
            df_all.at[idx, 'decision'] = "Exclusão"
            df_all.at[idx, 'validation_stage'] = "Rule-based"
            df_all.at[idx, 'justification'] = f"Tipo de documento diferente de Article: '{row['document_type']}'"
            df_all.at[idx, 'matched_criteria'] = "Estudos que não são artigos (Document Type diferente de Article)"
            continue
            
        # Check if Abstract is missing
        if not row['abstract'] or row['abstract'].lower() in ['nan', 'no abstract', 'abstract not available']:
            df_all.at[idx, 'decision'] = "Exclusão"
            df_all.at[idx, 'validation_stage'] = "Rule-based"
            df_all.at[idx, 'justification'] = "Artigo sem abstract disponível"
            df_all.at[idx, 'matched_criteria'] = "Artigos sem abstract disponível"
            continue
            
        # Check if Year is outside interval
        try:
            year_val = int(row['year'])
            if year_val < start_year or year_val > end_year:
                df_all.at[idx, 'decision'] = "Exclusão"
                df_all.at[idx, 'validation_stage'] = "Rule-based"
                df_all.at[idx, 'justification'] = f"Publicado em {year_val}, fora do intervalo {start_year}-{end_year}"
                df_all.at[idx, 'matched_criteria'] = "Estudos publicados fora do intervalo permitido"
                continue
        except (ValueError, TypeError):
            # If Year is missing/invalid, check if we exclude it
            df_all.at[idx, 'decision'] = "Exclusão"
            df_all.at[idx, 'validation_stage'] = "Rule-based"
            df_all.at[idx, 'justification'] = f"Ano de publicação inválido ou ausente: {row['year']}"
            df_all.at[idx, 'matched_criteria'] = "Estudos publicados fora do intervalo permitido"
            continue
            
    # Separate datasets
    # Rule-excluded or duplicates
    is_rule_excluded = (df_all['decision'] == "Exclusão")
    df_excluded = df_all[is_rule_excluded].copy()
    
    # Needs validation
    df_process = df_all[~is_rule_excluded].copy()
    df_process['validation_stage'] = "Pending"
    
    print(f"Rule-excluded / Duplicates: {len(df_excluded)}")
    print(f"Ready for LLM validation: {len(df_process)}")
    
    return df_process, df_excluded

if __name__ == "__main__":
    # Test loading
    try:
        proc, excl = load_and_preprocess_corpus("data", start_year=2020, end_year=2025)
        print("First pending article:")
        if len(proc) > 0:
            print("Title:", proc.iloc[0]['title'])
            print("Year:", proc.iloc[0]['year'])
    except Exception as e:
        print("Error during test:", e)
