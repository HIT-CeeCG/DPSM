import itertools
import pandas as pd

# 模型列表
models = ["Bert","ResNet101", "ResNet50"]

# 参数空间
batch_sizes = [64]
epochs = [100, 150, 200]

# 生成所有可能的并发组合（不统一参数）
def generate_all_combinations():
    records = []
    
    # 遍历并发模型数（2/3/4）
    for n_models in [2, 3, 4]:
        # 生成所有可能的模型组合
        for model_group in itertools.combinations(models, n_models):
            # 生成该组模型的所有batch_size组合（每个模型独立选择）
            for bs_comb in itertools.product(batch_sizes, repeat=n_models):
                # 生成该组模型的所有epoch组合（每个模型独立选择）
                for ep_comb in itertools.product(epochs, repeat=n_models):
                    
                    # 记录组合
                    param_dict = {
                        "models": "+".join(model_group),
                        "batch_sizes": str(dict(zip(model_group, bs_comb))),
                        "epochs": str(dict(zip(model_group, ep_comb)))
                    }
                    records.append(param_dict)
    return pd.DataFrame(records)

# 执行生成
df = generate_all_combinations()
df.to_csv("all_concurrent_combinations.csv", index=False)
print(f"生成完成！总组合数：{len(df)}")