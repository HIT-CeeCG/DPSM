import re
import matplotlib.pyplot as plt
import numpy as np
import os

def parse_log(log_file):
    sm_counts = {}
    pattern = re.compile(r'(X|Y)Block \d+ is running on SM (\d+)')

    with open(log_file, 'r') as f:
        for line in f:
            line = line.strip()
            match = pattern.search(line)
            if match:
                sm = int(match.group(2))
                sm_counts[sm] = sm_counts.get(sm, 0) + 1
    return sm_counts

def visualize_sm_counts(sm_counts, output_file):
    # Initialize counts for all SMs (0-83)
    all_sms = range(84)  # Assuming 84 SMs (0-83)
    counts = [sm_counts.get(sm, 0) for sm in all_sms]
    
    # Create a figure with 16:9 aspect ratio (width:height)
    fig_width = 16  # inches
    fig_height = 9   # inches
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    
    # Use original x_pos (1 position per SM) but adjust appearance
    x_pos = np.arange(0, 84, 1)
    bar_width = 0.8  # Reduced from default 0.8
    
    # Plot bars
    bars = ax.bar(x_pos, counts, width=bar_width, color='#1f77b4')
    
    # Set tight boundaries to remove whitespace
    ax.set_xlim(-0.5, 83.5)
    
    ax.set_xlabel('SM Index', fontsize=12)
    ax.set_ylabel('Number of Blocks', fontsize=12)
    
    # Show every 5th SM label to reduce clutter
    show_every = 5
    ax.set_xticks(x_pos[::show_every])
    ax.set_xticklabels(all_sms[::show_every], fontsize=10)
    
    # Rotate x-axis labels for readability
    plt.xticks(rotation=45, ha='right')
    
    # Add grid
    plt.grid(axis='y', alpha=0.5)
    
    # Add value labels only for non-zero bars
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}',
                    ha='center', va='bottom', fontsize=8)
    
    # Adjust title and layout
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python visualize_sm.py <log_file>")
        sys.exit(1)
    
    log_file = sys.argv[1]
    base_name = os.path.splitext(log_file)[0]
    output_file = f"{base_name}_counts.png"
    
    sm_data = parse_log(log_file)
    visualize_sm_counts(sm_data, output_file)
    print(f"Visualization saved to {output_file}")