import re

def parse_file_content(content):
    combo_entries = []
    scheduler_entries = []
    
    # 使用正则表达式匹配Combo和Scheduler条目
    combo_pattern = r'Combo Models: \{([^}]+)\}, Batches: \{([^}]+)\}, Epochs: \{([^}]+)\}, Times: \{([^}]+)\}'
    scheduler_pattern = r'Scheduler Models: \{([^}]+)\}, Batches: \{([^}]+)\}, Epochs: \{([^}]+)\}, Times: \{([^}]+)\}, DDL: \{([^}]+)\}'
    
    for combo_match in re.finditer(combo_pattern, content):
        models = [m.strip() for m in combo_match.group(1).split(',')]
        batches = [int(b.strip()) for b in combo_match.group(2).split(',')]
        epochs = [int(e.strip()) for e in combo_match.group(3).split(',')]
        times = [float(t.strip()) for t in combo_match.group(4).split(',')]
        
        combo_entries.append({
            'models': models,
            'batches': batches,
            'epochs': epochs,
            'times': times
        })
    
    for scheduler_match in re.finditer(scheduler_pattern, content):
        models = [m.strip() for m in scheduler_match.group(1).split(',')]
        batches = [int(b.strip()) for b in scheduler_match.group(2).split(',')]
        epochs = [int(e.strip()) for e in scheduler_match.group(3).split(',')]
        times = [float(t.strip()) for t in scheduler_match.group(4).split(',')]
        ddls = [float(d.strip()) for d in scheduler_match.group(5).split(',')]
        
        scheduler_entries.append({
            'models': models,
            'batches': batches,
            'epochs': epochs,
            'times': times,
            'ddls': ddls
        })
    
    return combo_entries, scheduler_entries

def calculate_success_rate(combo_entries, scheduler_entries):
    combo_success = 0
    scheduler_success = 0
    total = 0
    
    for combo, scheduler in zip(combo_entries, scheduler_entries):
        for c_time, s_time, ddl in zip(combo['times'], scheduler['times'], scheduler['ddls']):
            total += 1
            if c_time <= ddl:
                combo_success += 1
            if s_time <= ddl:
                scheduler_success += 1
    
    combo_rate = combo_success / total if total > 0 else 0
    scheduler_rate = scheduler_success / total if total > 0 else 0
    
    return combo_rate, scheduler_rate

def main():
    # 从文件中读取内容
    with open('/home/yongfuzhen/GPU-Sharing/benchmark/training/execution.log', 'r') as file:
        content = file.read()
    
    # 解析内容
    combo_entries, scheduler_entries = parse_file_content(content)
    
    # 计算成功率
    combo_rate, scheduler_rate = calculate_success_rate(combo_entries, scheduler_entries)
    
    # 打印结果
    print(f"Combo Models按时完成的比例: {combo_rate:.2%}")
    print(f"Scheduler Models按时完成的比例: {scheduler_rate:.2%}")

if __name__ == "__main__":
    main()