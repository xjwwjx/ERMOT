"""
Extract expression information from VisDrone dataset and write to seqmap.txt
"""

import os
import json
import glob

def extract_expression_info():
    # Test sequences from generate_visdrone_test.py
    test_video_list = [
        "uav0000013_01073_v",
        "uav0000072_06432_v",
        "uav0000126_00001_v",
        "uav0000239_12336_v",
        "uav0000266_04830_v",
        "uav0000278_00001_v",
        "uav0000289_06922_v",
        "uav0000308_01380_v",
    ]
    
    # Paths
    expression_root = "/home/xjw/datasets/VisDrone-MOT/VisDrone2019-MOT-train/expression"
    output_file = "/home/xjw/TempRMOT/datasets/rvd_data_path/seqmap.txt"
    
    # Collect all expression information
    expression_entries = []
    
    for seq_name in test_video_list:
        seq_path = os.path.join(expression_root, seq_name)
        
        if not os.path.exists(seq_path):
            print(f"Warning: Sequence path {seq_path} does not exist")
            continue
            
        # Find all JSON files in the sequence directory
        json_files = glob.glob(os.path.join(seq_path, "*.json"))
        
        for json_file in json_files:
            # Extract expression name from filename (without .json extension)
            expression_name = os.path.basename(json_file).replace('.json', '')
            
            # Read the JSON file to get expression content
            try:
                with open(json_file, 'r') as f:
                    expression_data = json.load(f)
                    
                # Format: "视频名称+表达"
                # For example: "uav0000013_01073_v+motorcycle"
                entry = f"{seq_name}+{expression_name}"
                expression_entries.append(entry)
                
                print(f"Added: {entry}")
                
            except Exception as e:
                print(f"Error reading {json_file}: {e}")
    
    # Write to output file
    with open(output_file, 'w') as f:
        for entry in expression_entries:
            f.write(entry + '\n')
    
    print(f"\nSuccessfully wrote {len(expression_entries)} entries to {output_file}")
    
    # Display some statistics
    print(f"\nStatistics:")
    for seq_name in test_video_list:
        seq_entries = [e for e in expression_entries if e.startswith(seq_name)]
        print(f"{seq_name}: {len(seq_entries)} expressions")

if __name__ == "__main__":
    extract_expression_info()