from transformers import T5Tokenizer # type: ignore

def test_tokenizer():
    model_name = "t5-base"
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    print("Tokenizer loaded successfully!")

test_tokenizer()
