"""
字符级分词器 (Character-Level Tokenizer)
=========================================

【原理】
分词器的作用是：把人类可读的文本 → 模型能处理的数字序列

大模型通常用 BPE / SentencePiece 等子词分词器，但它们的实现很复杂。
为了理解核心原理，我们用最简单的方案：字符级分词。

- "hello" → ['h', 'e', 'l', 'l', 'o']
- 每个字符对应一个唯一整数 ID：'h'→0, 'e'→1, 'l'→2, 'o'→3
- 所以 "hello" → [0, 1, 2, 2, 3]

优点：简单直观，词表小（通常几十到几百）
缺点：序列比子词分词长，无法处理未见字符

【关键概念】
  vocab_size  = 词表大小，即不同字符的总数（决定模型嵌入层的大小）
  encode()    = 文本 → ID 列表
  decode()    = ID 列表 → 文本
"""


class CharTokenizer:
    """字符级分词器：每个字符就是一个 token"""

    def __init__(self):
        # 字符 → ID 的映射表
        self.char_to_id = {}
        # ID → 字符的反向映射表
        self.id_to_char = {}
        # 词表大小
        self.vocab_size = 0

    def train(self, text: str):
        """
        从训练文本中构建词表。

        遍历文本中所有出现的字符，为每个字符分配一个唯一 ID。
        例如：text="abc" → char_to_id={'a':0, 'b':1, 'c':2}

        Args:
            text: 用于构建词表的文本
        """
        # 获取文本中所有不重复的字符，按出现顺序排列
        unique_chars = sorted(set(text))

        # 为每个字符分配 ID
        self.char_to_id = {ch: i for i, ch in enumerate(unique_chars)}

        # 构建反向映射
        self.id_to_char = {i: ch for i, ch in enumerate(unique_chars)}

        # 词表大小 = 不同字符的数量
        self.vocab_size = len(unique_chars)

    def encode(self, text: str) -> list[int]:
        """
        编码：文本 → ID 列表

        "hello" → [0, 1, 2, 2, 3]

        Args:
            text: 要编码的文本
        Returns:
            ID 列表
        """
        return [self.char_to_id[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        """
        解码：ID 列表 → 文本

        [0, 1, 2, 2, 3] → "hello"

        Args:
            ids: 要解码的 ID 列表
        Returns:
            还原后的文本
        """
        return "".join(self.id_to_char[i] for i in ids)

    def save(self, path: str):
        """保存分词器到文件"""
        import json
        data = {
            "char_to_id": self.char_to_id,
            "id_to_char": {str(k): v for k, v in self.id_to_char.items()},
            "vocab_size": self.vocab_size,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, path: str):
        """从文件加载分词器"""
        import json
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.char_to_id = data["char_to_id"]
        self.id_to_char = {int(k): v for k, v in data["id_to_char"].items()}
        self.vocab_size = data["vocab_size"]
