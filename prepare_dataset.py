from pathlib import Path
import json
from array import array
from tokenizer import CharTokenizer


def main():
    text_path = Path("train.txt")
    tokenizer_path = Path("tokenizer.json")

    if not text_path.exists():
        print("train.txt が見つかりません。")
        return

    if not tokenizer_path.exists():
        print("tokenizer.json が見つかりません。先に train_tokenizer.py を実行してください。")
        return

    tokenizer = CharTokenizer.load(tokenizer_path)

    text = text_path.read_text(encoding="utf-8")

    print("テキストをトークンIDに変換中...")
    ids = tokenizer.encode(text, add_special_tokens=False)

    # unsigned int 32bit として保存
    ids_array = array("I", ids)

    with open("train_ids.bin", "wb") as f:
        ids_array.tofile(f)

    meta = {
        "vocab_size": tokenizer.vocab_size,
        "num_tokens": len(ids),
        "data_file": "train_ids.bin",
        "tokenizer_file": "tokenizer.json",
        "dtype": "uint32"
    }

    with open("meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("変換完了")
    print(f"語彙数: {tokenizer.vocab_size}")
    print(f"トークン数: {len(ids)}")
    print("保存ファイル: train_ids.bin")
    print("メタ情報: meta.json")


if __name__ == "__main__":
    main()