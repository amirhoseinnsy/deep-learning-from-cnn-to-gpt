import torch
from models.model import GPTModel, generate, generate_beam
from data.data_loader import get_loaders, CharTokenizer
from scripts.train import train
from torch import optim

config = {
    "batch_size": 16,
    "block_size": 32,
    "max_iter": 5000,
    "eval_interval": 100,  
    "learning_rate": 1e-3,
    "n_embd": 64,
    "n_head": 4,
    "n_decoder_layers": 10,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu")
}

def GPT():
    train_loader, val_loader, vocab = get_loaders(
        path="data/dataset/friends.csv",
        batch_size=config["batch_size"],
        max_len=config["block_size"],
    )
    vocab_size = len(vocab)

    model = GPTModel(
        vocab_size=vocab_size,
        n_embd=config["n_embd"],
        n_head=config["n_head"],
        n_decoder_layers=config["n_decoder_layers"],
        block_size=config["block_size"]
    ).to(config["device"])

    optimizer = optim.Adam(model.parameters(), lr=config["learning_rate"])

    model, train_acc_hist, train_loss_hist, val_acc_hist, val_loss_hist = train(
        model=model,
        train_data=train_loader,
        val_data=val_loader,
        device=config["device"],
        optimizer=optimizer,
        epochs=config["max_iter"],
        save_epoch=1,
        patience=1
    )

    return model, train_acc_hist, train_loss_hist, val_acc_hist, val_loss_hist


def Generate():
    train_loader, val_loader, vocab = get_loaders(
        path="data/dataset/friends.csv",
        batch_size=config["batch_size"],
        max_len=config["block_size"],
        train_split=0.9,
        seed=42
    )

    model = GPTModel(
        vocab_size=len(vocab),
        n_embd=config["n_embd"],
        n_head=config["n_head"],
        n_decoder_layers=config["n_decoder_layers"],
        block_size=config["block_size"]
    ).to(config["device"])

    state_dict = torch.load("models/saved_models/Final.pth", map_location='cpu')
    model.load_state_dict(state_dict)

    char_tokenizer = CharTokenizer(vocab)

    generated = generate(
        model=model,
        start_token=2,
        max_new_tokens=50,
        block_size=model.block_size,
        temperature=0.1,
        top_k=30,
        device='cpu'
    )

    generated_tokens = generated
    print("Generate: ", char_tokenizer.decode(generated_tokens))


    prompt = "<start>"
    input_ids = char_tokenizer.encode(prompt).to('cpu')[:, :-1]
    beam_output = generate_beam(
        model=model,
        start_id=2,
        eos_id=3,
        max_new_tokens=50,
        block_size=model.block_size,
        beam_width=7,
        length_penalty=1,
        device='cpu'
    )
    # Generate:  d have to hav
    # Beam search result:  i know, i'm sorry. i'm s"
    # hat are you doing here?
    #  od, what are you doing?

    decoded = char_tokenizer.decode(beam_output, skip_prompt_len=input_ids.size(1))
    print("Beam search result:", decoded)

if __name__ == "__main__":
    Generate()

