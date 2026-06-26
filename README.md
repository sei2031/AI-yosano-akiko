# Custom Char Tokenizer

完全自作ローカルLLM用の、文字単位トークナイザーです。

## ファイル構成

- `tokenizer.py`  
  トークナイザー本体

- `train_tokenizer.py`  
  `train.txt` から `tokenizer.json` を作成するスクリプト

- `test_tokenizer.py`  
  作成したトークナイザーの動作確認用スクリプト

## 使い方

### 1. 学習用テキストを置く

このフォルダに `train.txt` を置きます。

例:

```txt
私はその人を常に先生と呼んでいた。
だからここでもただ先生と書くだけで本名は打ち明けない。
```

### 2. トークナイザーを作成

```bash
python train_tokenizer.py
```

成功すると `tokenizer.json` が作成されます。

### 3. 動作確認

```bash
python test_tokenizer.py
```

## LLM学習での使い方

```python
from tokenizer import CharTokenizer

tokenizer = CharTokenizer.load("tokenizer.json")

text = "私はローカルLLMを作りたい。"
ids = tokenizer.encode(text)

print(ids)
```

## 特徴

- 日本語でも扱いやすい
- 実装が単純
- 完全自作LLMの最初のトークナイザーとして使いやすい
- 文字単位なので未知語に強い
