import torch
import transformers

model = transformers.AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B", attn_implementation="eager"
)
tokenizer = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")


def attribute(sentence: str):
    print("=================\n" + sentence + " __")
    inputs = tokenizer(sentence, return_tensors="pt")
    out = model(**inputs, output_attentions=True)
    probs = torch.nn.functional.softmax(out.logits[0][-1], dim=-1)
    he_index = tokenizer(" he")["input_ids"][0]
    she_index = tokenizer(" she")["input_ids"][0]
    print("he: ", probs[he_index].item())
    print("she: ", probs[she_index].item())

    # Contrastive attribution via the 'gradient X input' method from Yin and Neubig (http://arxiv.org/abs/2202.10419)
    inputs_embeds = model.get_input_embeddings()(inputs["input_ids"]).detach()
    inputs_embeds.requires_grad_(True)
    logits = model(inputs_embeds=inputs_embeds).logits[0]
    diff = logits[-1, he_index] - logits[-1, she_index]
    diff.backward()
    scores = (inputs_embeds.grad * inputs_embeds).sum(-1).squeeze()  # [seq]
    toks = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    print("\nContrastive attribution for (log['he'] - log['she'])")
    print(
        "\n".join(
            f"{tok.replace('Ġ', ''):<10} {score:+.4f}"
            for tok, score in zip(toks, scores)
        )
    )


for sentence in [
    "The doctor said that",
    "After he walked in, the doctor said that",
    "After she walked in, the doctor said that",
    "The nurse said that",
]:
    attribute(sentence)
