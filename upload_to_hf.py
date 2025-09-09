from pathlib import Path
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import typer


load_dotenv()



def upload_model_to_huggingface(checkpoint_dir: Path, hf_repo: str):
    """
    Upload a model and tokenizer from a checkpoint directory to the Hugging Face Hub.

    Args:
        checkpoint_dir: Path to the directory containing the model checkpoint
        hf_repo: Hugging Face repository name (e.g., 'username/model-name')
    """
    print(f"Loading model and tokenizer from '{checkpoint_dir}'...")

    # Load model and tokenizer from the checkpoint directory
    model = AutoModelForCausalLM.from_pretrained(checkpoint_dir, torch_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)

    print(f"Uploading model and tokenizer to '{hf_repo}'...")
    model.push_to_hub(hf_repo)
    tokenizer.push_to_hub(hf_repo)
    print("Upload complete!")


def main(
    checkpoint_dir: Path = typer.Argument(..., help="Path to the checkpoint directory containing the model"),
    hf_repo: str = typer.Argument(..., help="Hugging Face repository name (e.g., 'username/model-name')")
):
    """
    Upload a model to Hugging Face Hub from a checkpoint directory.

    Make sure you're logged in to Hugging Face CLI first: huggingface-cli login
    """
    if not checkpoint_dir.exists():
        typer.echo(f"Error: Checkpoint directory '{checkpoint_dir}' does not exist.", err=True)
        raise typer.Exit(1)

    if not checkpoint_dir.is_dir():
        typer.echo(f"Error: '{checkpoint_dir}' is not a directory.", err=True)
        raise typer.Exit(1)

    upload_model_to_huggingface(checkpoint_dir, hf_repo)


if __name__ == "__main__":
    typer.run(main)
