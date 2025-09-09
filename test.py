from pathlib import Path

from datasets import load_dataset, IterableDataset, Audio
from dotenv import load_dotenv
import soundfile as sf
import torch
import torchaudio
from transformers import AutoTokenizer

from src.mimi import MimiModel


load_dotenv()


def tokenize_audio(
    audio: torch.Tensor,  # [B, C, T]
    starting_offset: int = 151673,
    codebook_size: int = 2048,
) -> list[int]:
    codes = []

    assert audio.ndim == 3, "Audio tensor must be 3-dimensional."
    assert audio.shape[1] == 8, "Audio tensor must have 8 codebooks (channels)."

    for time in range(audio.shape[2]):
        for codebook in range(audio.shape[1]):
            token_id = audio[0, codebook, time].item()
            offset = starting_offset + (codebook * codebook_size)  # [0-7]
            codes.append(token_id + offset)

    return codes

def flatten_audio_codes(audio: torch.Tensor, codebooks: int = 8) -> list[int]:
    ret = []

    assert audio.ndim == 3, "Audio tensor must be 3-dimensional."
    assert audio.shape[1] == codebooks, f"Audio tensor must have {codebooks} codebooks (channels)."

    for time in range(audio.shape[2]):
        for codebook in range(audio.shape[1]):
            code = audio[0, codebook, time].item()
            ret.append(code)

    return ret



def detokenize_audio(
    audio_tokens: list[int],
    starting_offset: int = 151673,
    codebook_size: int = 2048,
    num_codebooks: int = 8,
) -> torch.Tensor:
    ret = []

    assert len(audio_tokens) % num_codebooks == 0, f"Audio tokens must be divisible by {num_codebooks} codebooks"

    for n in range(0, len(audio_tokens), num_codebooks):
        batch_tokens = audio_tokens[n:n + num_codebooks]

        # Initialize output tensor for this batch [1, 8, 1]
        audio_step = torch.zeros((1, num_codebooks, 1), dtype=torch.int64)

        for codebook in range(num_codebooks):
            token_id = batch_tokens[codebook]
            offset = starting_offset + (codebook * codebook_size)
            original_code = token_id - offset
            audio_step[0, codebook, 0] = original_code

        ret.append(audio_step)
    return torch.cat(ret, dim=2)


def main(
    mimi: str = "kyutai/mimi",
    codebooks: int = 8,
    # output_directory: Path = Path("model"),
) -> None:
    encoder: MimiModel = MimiModel.from_pretrained(
        hf_repo="kyutai/tts-1.6b-en_fr",
        model_name="tokenizer-e351c8d8-checkpoint125.safetensors",
    )

    encoder.set_num_codebooks(codebooks)


    dataset = load_dataset("jspaulsen/emilia-en-mimi", split="train")
    sample = dataset[0]
    input_ids = sample['input_ids']

    # input_ids is a flat list of audio codes, we need to convert it to [8, T]
    tensor = torch.tensor(input_ids, dtype=torch.int64)
    tensor = tensor.view(1, -1)
    tensor = tensor.view(1, 8, -1)

    print(tensor)


    decoded = encoder.decode(tensor)  # [B, K, T]
    decoded = decoded.squeeze(0)  # Remove batch and channel dimensions
    torchaudio.save("decoded_emilia.wav", decoded, 24000)


    path = "Emilia-YODAS/EN/*.tar" # Same for Emilia; just replace "Emilia-YODAS/" with "Emilia/"
    dataset: IterableDataset = load_dataset("amphion/Emilia-Dataset", data_files={"en": path}, split="en", streaming=True)
    dataset = dataset.cast_column("mp3", Audio(sampling_rate=24000))

    sample = next(iter(dataset))
    audio = sample["mp3"]["array"]

    audio = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)  # Add batch dimension
    # audio = audio.unsqueeze(0)  # Add channel dimension
    torchaudio.save("decoded_emilia_from_streaming.wav", audio, 24000)


if __name__ == "__main__":
    main()
