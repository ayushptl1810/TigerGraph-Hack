import tiktoken
import os
import glob
import json

def reconstruct_abstract(inverted_index):
    if not inverted_index:
        return ""
    
    # Find the maximum index to determine the length of the abstract
    max_index = 0
    for indices in inverted_index.values():
        if indices:
            max_index = max(max_index, max(indices))
    
    # Create a list of words in the correct order
    abstract_list = [""] * (max_index + 1)
    for word, indices in inverted_index.items():
        for index in indices:
            abstract_list[index] = word
            
    return " ".join(abstract_list)

def main():
    enc = tiktoken.get_encoding("cl100k_base")  # GPT-4/Claude approximate
    
    # Use all downloaded files or a large sample
    files = glob.glob("aiml_data/*.json")
    if not files:
        print("No files found in aiml_data/")
        return
        
    sample_size = min(len(files), 500)
    sample_files = files[:sample_size]
    
    total_content_tokens = 0
    total_files_processed = 0
    
    for f in sample_files:
        try:
            with open(f, 'r') as fh:
                data = json.load(fh)
                
                # Extract text fields
                title = data.get("title") or ""
                abstract = reconstruct_abstract(data.get("abstract_inverted_index"))
                
                # Combine relevant content
                content = f"{title}\n\n{abstract}"
                
                # Count tokens
                tokens = enc.encode(content)
                total_content_tokens += len(tokens)
                total_files_processed += 1
        except Exception as e:
            continue

    if total_files_processed == 0:
        print("Could not process any files.")
        return

    avg_per_file = total_content_tokens / total_files_processed
    actual_total_files = len(files)
    
    print(f"--- Actual Content Tokens (Title + Abstract) ---")
    print(f"Files Sampled: {total_files_processed}")
    print(f"Avg tokens/file: {avg_per_file:,.0f}")
    print(f"Total files in directory: {actual_total_files:,}")
    print(f"Estimated total content tokens: {avg_per_file * actual_total_files:,.0f}")

if __name__ == "__main__":
    main()