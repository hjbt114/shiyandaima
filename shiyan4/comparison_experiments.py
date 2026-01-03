import json
import time
from training_and_testing import run_experiment

def main():
    print("Starting comparison experiments...")
    start_time = time.time()
    
    # 定义要运行的实验配置
    experiments = [
        # 原始Transformer模型
        {
            'model_type': 'transformer',
            'pos_encoding': 'sinusoidal',
            'tokenizer_type': 'bpe',
            'name': 'Original Transformer'
        }
    ]
    
    # 运行所有实验
    results = []
    for i, exp_config in enumerate(experiments):
        print(f"\n--- Experiment {i+1}/{len(experiments)} ---")
        print(f"Model: {exp_config['name']}")
        print(f"Configuration: {exp_config}")
        
        # 运行实验
        result = run_experiment(
            model_type=exp_config['model_type'],
            pos_encoding=exp_config['pos_encoding'],
            tokenizer_type=exp_config['tokenizer_type']
        )
        
        # 添加实验名称
        result['name'] = exp_config['name']
        results.append(result)
    
    # 保存实验结果
    with open('experiment_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    total_time = time.time() - start_time
    print(f"\n=== All Experiments Completed ===")
    print(f"Total time: {total_time:.2f} seconds")
    
    # 打印实验结果摘要
    print("\n=== Experiment Results Summary ===")
    print(f"{'Model':<30} {'Params':<15} {'Time (s)':<12} {'Final Loss':<12}")
    print("-" * 70)
    
    for result in results:
        model_name = result['name']
        params = f"{result['parameters']:,}"
        time_taken = f"{result['training_stats']['training_time']:.2f}"
        final_loss = f"{result['training_stats']['final_loss']:.4f}"
        
        print(f"{model_name:<30} {params:<15} {time_taken:<12} {final_loss:<12}")
    
    print("\nResults saved to experiment_results.json")
    
    return results

def analyze_results(results_file: str = 'experiment_results.json'):
    """
    分析实验结果
    """
    with open(results_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    print("\n=== Detailed Results Analysis ===")
    
    for result in results:
        print(f"\n--- {result['name']} ---")
        print(f"Model Type: {result['model_type']}")
        print(f"Pos Encoding: {result['pos_encoding']}")
        print(f"Tokenizer: {result['tokenizer_type']}")
        print(f"Parameters: {result['parameters']:,}")
        print(f"Training Time: {result['training_stats']['training_time']:.2f} seconds")
        print(f"Final Loss: {result['training_stats']['final_loss']:.4f}")
        
        # 打印每轮的损失
        print("\nEpoch Losses:")
        for epoch in result['training_stats']['epoch_stats']:
            print(f"  Epoch {epoch['epoch']}: Train={epoch['train_loss']:.4f}, Val={epoch['val_loss']:.4f}")

def generate_comparison_table(results_file: str = 'experiment_results.json') -> str:
    """
    生成对比表格
    """
    with open(results_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    table = "| Model Configuration | Training Time | Final Loss | Parameters |\n"
    table += "|-------------------|---------------|------------|------------|\n"
    
    for result in results:
        row = f"| {result['name']} | {result['training_stats']['training_time']:.2f}s | {result['training_stats']['final_loss']:.4f} | {result['parameters']:,} |\n"
        table += row
    
    return table

if __name__ == "__main__":
    results = main()
    analyze_results()
    
    # 生成Markdown对比表格
    md_table = generate_comparison_table()
    with open('comparison_table.md', 'w', encoding='utf-8') as f:
        f.write(md_table)
    
    print(f"\nComparison table saved to comparison_table.md")