import json
import sentencepiece as spm
from collections import defaultdict
from typing import List, Dict

class SimpleTokenizer:
    """
    基础分词器，用于Mamba模型
    """
    def __init__(self):
        self.vocab = {
            '<pad>': 0,
            '<sos>': 1,
            '<eos>': 2,
            '<unk>': 3
        }
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        self.vocab_size = 4
        
    def fit(self, texts: List[str]):
        """
        构建词汇表
        """
        char_counts = defaultdict(int)
        for text in texts:
            for char in text:
                char_counts[char] += 1
        
        # 按频率排序，添加到词汇表
        for char, count in sorted(char_counts.items(), key=lambda x: -x[1]):
            if char not in self.vocab:
                self.vocab[char] = self.vocab_size
                self.inv_vocab[self.vocab_size] = char
                self.vocab_size += 1
        
    def encode(self, text: str) -> List[int]:
        """
        将文本编码为token IDs
        """
        tokens = [self.vocab.get(c, self.vocab['<unk>']) for c in text]
        return [self.vocab['<sos>']] + tokens + [self.vocab['<eos>']]
    
    def decode(self, token_ids: List[int]) -> str:
        """
        将token IDs解码为文本
        """
        text = ''.join([self.inv_vocab.get(id, '<unk>') for id in token_ids])
        return text.replace('<sos>', '').replace('<eos>', '').replace('<pad>', '')

class BPETokenizer:
    """
    简化版BPE分词器
    """
    def __init__(self, vocab_size: int = 10000):
        self.vocab_size = vocab_size
        self.vocab = {
            '<pad>': 0,
            '<sos>': 1,
            '<eos>': 2,
            '<unk>': 3
        }
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        self.merges = {}
    
    def get_stats(self, word_freqs):
        """
        计算字符对频率
        """
        pairs = defaultdict(int)
        for word, freq in word_freqs.items():
            symbols = word.split()
            for i in range(len(symbols)-1):
                pairs[symbols[i], symbols[i+1]] += freq
        return pairs
    
    def merge_vocab(self, pair, word_freqs):
        """
        合并最频繁的字符对
        """
        v_out = {}
        bigram = ' '.join(pair)
        replacement = ''.join(pair)
        for word, freq in word_freqs.items():
            w_out = word.replace(bigram, replacement)
            v_out[w_out] = freq
        return v_out
    
    def fit(self, texts: List[str]):
        """
        训练BPE模型
        """
        # 预处理文本
        word_freqs = defaultdict(int)
        for text in texts:
            words = text.lower().split()
            for word in words:
                word_freqs[' '.join(word) + ' </w>'] += 1
        
        # 初始化字符词汇表
        chars = set()
        for word in word_freqs.keys():
            chars.update(word.split())
        
        for char in chars:
            if char not in self.vocab:
                self.vocab[char] = len(self.vocab)
                self.inv_vocab[len(self.inv_vocab)] = char
        
        # 执行BPE合并
        while len(self.vocab) < self.vocab_size:
            pairs = self.get_stats(word_freqs)
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            word_freqs = self.merge_vocab(best, word_freqs)
            self.merges[best] = len(self.vocab)
            self.vocab[''.join(best)] = len(self.vocab)
            self.inv_vocab[len(self.inv_vocab)] = ''.join(best)
    
    def encode(self, text: str) -> List[int]:
        """
        将文本编码为token IDs
        """
        # 简单实现，直接用空格分词
        words = text.lower().split()
        tokens = [self.vocab['<sos>']]
        
        for word in words:
            word += ' </w>'
            tokens.append(self.vocab.get(word, self.vocab['<unk>']))
        
        tokens.append(self.vocab['<eos>'])
        return tokens
    
    def decode(self, token_ids: List[int]) -> str:
        """
        将token IDs解码为文本
        """
        text = ''
        for id in token_ids:
            if id == self.vocab['<sos>'] or id == self.vocab['<eos>']:
                continue
            if id == self.vocab['<pad>']:
                text += ' '
                continue
            token = self.inv_vocab.get(id, '<unk>')
            if token.endswith(' </w>'):
                text += token[:-4] + ' '
            else:
                text += token
        return text.strip()

class SentencePieceTokenizer:
    """
    SentencePiece分词器
    """
    def __init__(self, vocab_size: int = 10000):
        self.vocab_size = vocab_size
        self.tokenizer = None
    
    def fit(self, texts: List[str], model_prefix: str = 'spm'):
        """
        训练SentencePiece模型
        """
        # 将文本保存到临时文件
        with open('temp_texts.txt', 'w', encoding='utf-8') as f:
            for text in texts:
                f.write(text + '\n')
        
        # 训练SentencePiece模型
        spm.SentencePieceTrainer.train(
            input='temp_texts.txt',
            model_prefix=model_prefix,
            vocab_size=self.vocab_size,
            model_type='unigram',
            pad_id=0,
            bos_id=1,
            eos_id=2,
            unk_id=3
        )
        
        # 加载训练好的模型
        self.tokenizer = spm.SentencePieceProcessor()
        self.tokenizer.load(f'{model_prefix}.model')
    
    def encode(self, text: str) -> List[int]:
        """
        将文本编码为token IDs
        """
        return [self.tokenizer.bos_id()] + self.tokenizer.encode(text) + [self.tokenizer.eos_id()]
    
    def decode(self, token_ids: List[int]) -> str:
        """
        将token IDs解码为文本
        """
        return self.tokenizer.decode(token_ids)
    
    def load_model(self, model_path: str):
        """
        加载预训练的SentencePiece模型
        """
        self.tokenizer = spm.SentencePieceProcessor()
        self.tokenizer.load(model_path)

def create_tokenizers(dataset_path: str = 'wmt14_de_en.json'):
    """
    创建并保存所有分词器
    """
    # 加载数据集
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    # 提取所有文本
    all_texts = []
    for split in ['train', 'test']:
        for item in dataset[split]:
            all_texts.append(item['de'])
            all_texts.append(item['en'])
    
    # 1. 创建并训练BPE分词器
    print("Creating BPE tokenizer...")
    bpe_tokenizer = BPETokenizer(vocab_size=176)
    bpe_tokenizer.fit(all_texts)
    
    # 2. 创建并训练SentencePiece分词器
    print("Creating SentencePiece tokenizer...")
    sp_tokenizer = SentencePieceTokenizer(vocab_size=176)
    sp_tokenizer.fit(all_texts, model_prefix='spm_transformer')
    
    # 3. 创建并训练基础分词器
    print("Creating Simple tokenizer...")
    simple_tokenizer = SimpleTokenizer()
    simple_tokenizer.fit(all_texts)
    
    return bpe_tokenizer, sp_tokenizer, simple_tokenizer

if __name__ == "__main__":
    # 测试分词器
    test_texts = [
        "Dies ist ein Test Satz.",
        "This is a test sentence."
    ]
    
    # 测试BPE分词器
    bpe = BPETokenizer(vocab_size=100)
    bpe.fit(test_texts)
    print("BPE Tokenizer:")
    print(f"Vocab size: {bpe.vocab_size}")
    print(f"Encode: {bpe.encode(test_texts[0])}")
    print(f"Decode: {bpe.decode(bpe.encode(test_texts[0]))}")
    
    # 测试SentencePiece分词器
    sp = SentencePieceTokenizer(vocab_size=100)
    sp.fit(test_texts, model_prefix='test_spm')
    print("\nSentencePiece Tokenizer:")
    print(f"Encode: {sp.encode(test_texts[1])}")
    print(f"Decode: {sp.decode(sp.encode(test_texts[1]))}")
    
    # 测试基础分词器
    simple = SimpleTokenizer()
    simple.fit(test_texts)
    print("\nSimple Tokenizer:")
    print(f"Vocab size: {simple.vocab_size}")
    print(f"Encode: {simple.encode(test_texts[0])}")
    print(f"Decode: {simple.decode(simple.encode(test_texts[0]))}")