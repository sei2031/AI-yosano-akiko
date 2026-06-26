import json
from pathlib import Path
from typing import List, Dict


class CharTokenizer:
    """
    完全自作用の文字単位トークナイザー。
    日本語テキストを1文字ずつトークンIDに変換する。

    特殊トークン:
    <PAD> : パディング用
    <UNK> : 未知文字用
    <BOS> : 文章開始
    <EOS> : 文章終了
    """

    def __init__(self, token_to_id: Dict[str, int]):
        self.token_to_id = token_to_id
        self.id_to_token = {v: k for k, v in token_to_id.items()}

        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"

        self.pad_id = self.token_to_id[self.pad_token]
        self.unk_id = self.token_to_id[self.unk_token]
        self.bos_id = self.token_to_id[self.bos_token]
        self.eos_id = self.token_to_id[self.eos_token]

    @classmethod
    def train_from_text(cls, text: str):
        """
        テキストから語彙を作成する。
        出現した文字をすべて語彙に入れる。
        """
        special_tokens = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]

        chars = sorted(list(set(text)))
        token_to_id = {}

        for token in special_tokens:
            token_to_id[token] = len(token_to_id)

        for ch in chars:
            if ch not in token_to_id:
                token_to_id[ch] = len(token_to_id)

        return cls(token_to_id)

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """
        文字列をトークンID列に変換する。
        """
        ids = []

        if add_special_tokens:
            ids.append(self.bos_id)

        for ch in text:
            ids.append(self.token_to_id.get(ch, self.unk_id))

        if add_special_tokens:
            ids.append(self.eos_id)

        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        トークンID列を文字列に戻す。
        """
        tokens = []

        for i in ids:
            token = self.id_to_token.get(int(i), self.unk_token)

            if skip_special_tokens and token in [
                self.pad_token,
                self.unk_token,
                self.bos_token,
                self.eos_token,
            ]:
                continue

            tokens.append(token)

        return "".join(tokens)

    def save(self, path: str):
        """
        tokenizer.json として保存する。
        """
        path = Path(path)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.token_to_id, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str):
        """
        tokenizer.json から読み込む。
        """
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            token_to_id = json.load(f)

        return cls(token_to_id)

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)
