from tokenizers import Tokenizer

tokenizer = Tokenizer.from_pretrained("bert-base-multilingual-cased")

examples = ["курс; Курс; КУРС; курс; курс-онлайн"]
for example in examples:
    encoding = tokenizer.encode(example, add_special_tokens=False)
    print(repr(example), len(encoding.ids), encoding.tokens)

texts = [
    "Open the materials for the next lesson.",
    "Открой материалы следующего занятия.",
]
kol=0
for text in texts:
    encoding = tokenizer.encode(text, add_special_tokens=False)
    if kol==0:
        print('EN:',len(text),'Символы',len(encoding.ids),'токенов',text,f'{len(text)/len(encoding.ids):.2f}',)
        kol=1
    else:
        print('RU:', len(text),'Символы',len(encoding.ids),'токенов',text,f'{len(text)/len(encoding.ids):.2f}',)

tokenizer1 = Tokenizer.from_pretrained("FacebookAI/xlm-roberta-base")
kol1=0
for text in texts:
    encoding = tokenizer1.encode(text, add_special_tokens=False)
    if kol1==0:
        print('EN:',len(text),'Символы',len(encoding.ids),'токенов',text,f'{len(text)/len(encoding.ids):.2f}', encoding.tokens)
        kol1=1
    else:
        print('RU:', len(text),'Символы',len(encoding.ids),'токенов',text,f'{len(text)/len(encoding.ids):.2f}', encoding.tokens)

text = "Материалы курса опубликованы."

plain = tokenizer.encode(text, add_special_tokens=False)
print('Без специальных токенов:')
print('tokens = ', plain.tokens)
print('special_tokens_mask =', plain.special_tokens_mask)

model_input = tokenizer.encode(text, add_special_tokens=True)
print('С специальных токенов:')
print('tokens = ', model_input.tokens)
print('special_tokens_mask =', model_input.special_tokens_mask)

for token in ["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"]:
    print(token, tokenizer.token_to_id(token))

pair = tokenizer.encode(
    "Преподаватель добавил новый модуль.",
    "Студент открыл материалы занятия.",
    add_special_tokens=True,
)
print('tokens = ', encoding.tokens) # type: ignore
print('pair.special_tokens_mask = ', pair.special_tokens_mask)
print('type_ids = ', pair.type_ids)
print('attention_mask =', pair.attention_mask)

pad_id = tokenizer.token_to_id("[PAD]")
tokenizer.enable_padding(pad_id=pad_id, pad_token="[PAD]")


batch = tokenizer.encode_batch([
    'Открыто.; Материалы открыты.; Материалы следующего занятия доступны в учебной системе.'
])
for encoding in batch:
    print('tokens = ', encoding.tokens)
    print('attention_mask = ', encoding.attention_mask)
    print('special_tokens_mask = ', encoding.special_tokens_mask)