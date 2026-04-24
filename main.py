```python
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained('Helsinki-NLP/opus-mt-fr-en')
model = AutoModelForSeq2SeqLM.from_pretrained('Helsinki-NLP/opus-mt-fr-en')

input_str = "Bonjour, comment puis-je utiliser l'IA pour la création de contenu ?"

custom_encoder = lambda x: tokenizer(x, return_tensors='pt')
def translate_input(input_str):
    encoding = custom_encoder(input_str)
    output = model.generate(**encoding)
    return tokenizer.decode(output[0], skip_special_tokens=True)

print(translate_input("Bonjour, comment puis-je utiliser l'IA pour la création de contenu ?"))
```
