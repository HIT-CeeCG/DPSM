import re
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import os

def parse_log(log_file):
    sm_info = {}
    x_pattern = re.compile(r'XBlock (\d+) is running on SM (\d+)')
    y_pattern = re.compile(r'YBlock (\d+) is running on SM (\d+)')

    with open(log_file, 'r') as f:
        for line in f:
            line = line.strip()
            if 'XBlock' in line:
                match = x_pattern.search(line)
                if match:
                    block_id, sm_id = int(match.group(1)), int(match.group(2))
                    sm_info.setdefault(sm_id, {'x':0, 'y':0})['x'] += 1
            elif 'YBlock' in line:
                match = y_pattern.search(line)
                if match:
                    block_id, sm_id = int(match.group(1)), int(match.group(2))
                    sm_info.setdefault(sm_id, {'x':0, 'y':0})['y'] += 1
    return sm_info

def normalize(count, max_count):
    return count / max_count if max_count > 0 else 0

def visualize_sm_usage(sm_info, output_file):
    # Check empty data
    if not sm_info:
        print("[WARNING] No valid SM allocation data found in log")
        plt.close()
        return

    rows, cols = 4, 21
    fig, ax = plt.subplots(figsize=(20, 4))
    
    # Setup axes
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])

    # Calculate max counts
    max_x = max(info['x'] for info in sm_info.values())
    max_y = max(info['y'] for info in sm_info.values())

    # Draw SM blocks
    for sm_id in range(rows * cols):
        color = '#CCCCCC'  # Default for unused
        if sm_id in sm_info:
            x_count = sm_info[sm_id]['x']
            y_count = sm_info[sm_id]['y']
            
            alpha_x = normalize(x_count, max_x)
            alpha_y = normalize(y_count, max_y)
            
            if x_count > 0 and y_count > 0:
                color = (0.5, 0, 0.5, (alpha_x + alpha_y)/2)  # Purple mix
            elif x_count > 0:
                color = (1, 0, 0, alpha_x)  # Red
            elif y_count > 0:
                color = (0, 0, 1, alpha_y)  # Blue
            
            rect = Rectangle((sm_id%cols, sm_id//cols), 1, 1, 
                            edgecolor='black', facecolor=color, linewidth=0.5)
            ax.add_patch(rect)

    # Create legend
    legend_elements = [
        Rectangle((0,0),1,1, color=(1,0,0,0.5), label='Kernel X (Alpha=Count)'),
        Rectangle((0,0),1,1, color=(0,0,1,0.5), label='Kernel Y (Alpha=Count)'),
        Rectangle((0,0),1,1, color=(0.5,0,0.5,0.5), label='Both (Mixed Count)'),
        Rectangle((0,0),1,1, color='#CCCCCC', label='Unused')
    ]
    ax.legend(handles=legend_elements, 
             loc='upper right',
             bbox_to_anchor=(1.15, 1),
             prop={'size': 8})

    plt.title('SM Allocation Heatmap (4x21 Grid)')
    plt.savefig(output_file, bbox_inches='tight', dpi=300)
    plt.close()

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python visualize_sm.py <log_file>")
        sys.exit(1)
    
    log_file = sys.argv[1]
    base_name = os.path.splitext(log_file)[0]
    output_file = f"{base_name}.png"
    
    sm_data = parse_log(log_file)
    visualize_sm_usage(sm_data, output_file)
    print(f"Visualization saved to {output_file}")