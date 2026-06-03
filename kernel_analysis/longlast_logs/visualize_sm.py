import re
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import os

def parse_log(log_file):
    sm_info = {}
    x_pattern = re.compile(r'XBlock \d+ is running on SM (\d+)')
    y_pattern = re.compile(r'YBlock \d+ is running on SM (\d+)')

    with open(log_file, 'r') as f:
        for line in f:
            line = line.strip()
            sm = None
            if 'XBlock' in line:
                match = x_pattern.search(line)
                if match:
                    sm = int(match.group(1))
                    if sm not in sm_info:
                        sm_info[sm] = {'x': False, 'y': False}
                    sm_info[sm]['x'] = True
            elif 'YBlock' in line:
                match = y_pattern.search(line)
                if match:
                    sm = int(match.group(1))
                    if sm not in sm_info:
                        sm_info[sm] = {'x': False, 'y': False}
                    sm_info[sm]['y'] = True
    return sm_info

def visualize_sm_usage(sm_info, output_file):
    rows = 4
    cols = 21
    fig, ax = plt.subplots(figsize=(20, 4))
    
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])

    # Draw grid and SM blocks
    for sm_id in range(rows * cols):
        row = sm_id // cols
        col = sm_id % cols
        
        # Determine color
        color = '#CCCCCC'  # Default gray
        if sm_id in sm_info:
            if sm_info[sm_id]['x'] and sm_info[sm_id]['y']:
                color = '#800080'  # Purple
            elif sm_info[sm_id]['x']:
                color = '#FF0000'   # Red
            elif sm_info[sm_id]['y']:
                color = '#0000FF'   # Blue

        rect = Rectangle((col, row), 1, 1, 
                        edgecolor='black', 
                        facecolor=color,
                        linewidth=0.5)
        ax.add_patch(rect)

    # Create legend
    legend_elements = [
        Rectangle((0,0),1,1, color='#FF0000', label='Kernel X'),
        Rectangle((0,0),1,1, color='#0000FF', label='Kernel Y'),
        Rectangle((0,0),1,1, color='#800080', label='Both'),
        Rectangle((0,0),1,1, color='#CCCCCC', label='Unused')
    ]
    ax.legend(handles=legend_elements, 
             loc='upper right',
             bbox_to_anchor=(1.15, 1),
             prop={'size': 8})

    plt.title('SM Allocation Visualization (4x21 Grid)')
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