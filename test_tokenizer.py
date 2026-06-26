from tokenizer import CharTokenizer


def main():
    tokenizer = CharTokenizer.load("tokenizer.json")

    text = "私はローカルLLMを作りたい。"
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)

    print("元テキスト:")
    print(text)
    print()
    print("トークンID:")
    print(ids)
    print()
    print("復元:")
    print(decoded)


if __name__ == "__main__":
    main()
