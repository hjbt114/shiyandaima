import json
import os
from typing import List, Dict

# 模拟的德英翻译数据
sample_data = [
    ("Dies ist ein einfaches Beispiel.", "This is a simple example."),
    ("Ich liebe künstliche Intelligenz.", "I love artificial intelligence."),
    ("Das Wetter ist heute schön.", "The weather is nice today."),
    ("Programmieren macht Spaß.", "Programming is fun."),
    ("Maschinelles Lernen ist faszinierend.", "Machine learning is fascinating."),
    ("Transformer Modelle revolutionieren die NLP.", "Transformer models are revolutionizing NLP."),
    ("Python ist eine beliebte Programmiersprache.", "Python is a popular programming language."),
    ("Deep Learning erfordert viel Daten.", "Deep learning requires a lot of data."),
    ("Die Sonne scheint hell.", "The sun is shining brightly."),
    ("Ich trinke gerne Kaffee.", "I like to drink coffee."),
]

def generate_dataset() -> Dict[str, List[Dict[str, str]]]:
    """
    生成模拟的WMT14德英翻译数据集
    """
    # 生成100条训练数据
    train_data = []
    for i in range(100):
        de, en = sample_data[i % len(sample_data)]
        train_data.append({
            'de': f"{de} #{i}",
            'en': f"{en} #{i}"
        })
    
    # 生成10条测试数据
    test_data = []
    for i in range(10):
        de, en = sample_data[i % len(sample_data)]
        test_data.append({
            'de': f"Test: {de}",
            'en': f"Test: {en}"
        })
    
    return {
        'train': train_data,
        'test': test_data
    }

def main():
    print("Generating WMT14 DE-EN dataset...")
    
    dataset = generate_dataset()
    
    # 保存数据集到文件
    with open('wmt14_de_en.json', 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    
    print(f"Dataset generated successfully!")
    print(f"Training samples: {len(dataset['train'])}")
    print(f"Testing samples: {len(dataset['test'])}")
    print("Dataset saved to: wmt14_de_en.json")

if __name__ == "__main__":
    main()