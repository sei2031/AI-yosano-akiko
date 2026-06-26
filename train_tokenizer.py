from pathlib import Path
from tokenizer import CharTokenizer


def clean_text(text: str) -> str:
    """
    最低限の前処理。
    研究用にログを残しやすいよう、強く消しすぎない設定。
    """
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # 空白行を整理
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]

    return "\n".join(lines)


def main():
    input_path = Path("train.txt")
    output_path = Path("tokenizer.json")

    if not input_path.exists():
        print("train.txt が見つかりません。")
        print("このファイルと同じフォルダに、学習用テキスト train.txt を置いてください。")
        return

    text = input_path.read_text(encoding="utf-8")
    text = clean_text(text)

    tokenizer = CharTokenizer.train_from_text(text)
    tokenizer.save(output_path)

    encoded = tokenizer.encode(text[:100])
    decoded = tokenizer.decode(encoded)

    print("トークナイザーを作成しました。")
    print(f"語彙数: {tokenizer.vocab_size}")
    print(f"保存先: {output_path}")
    print()
    print("エンコード例:")
    print(encoded[:50])
    print()
    print("デコード例:")
    print(decoded[:100])


if __name__ == "__main__":
    main()
