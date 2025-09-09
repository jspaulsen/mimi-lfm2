import torch

from transformers.models.qwen2.tokenization_qwen2_fast import Qwen2TokenizerFast

from src.mimi import MimiModel


# This is the beginning offset for the audio code tokens.
# There are 2048 * n codes, where n is the number of codebooks (8).
AUDIO_CODE_TOKEN_OFFSET = 64408

# [bos]<|soh|><|sot|>[text]<|eot|><|eoh|><|som|><|sos|>[speech]<|eos|><|eom|>
BOS_TOKEN = 1

SOH = 64400
EOH = 64401
SOT = 64402
EOT = 64403
SOM = 64404
EOM = 64405
SOS = 64406
EOS = 64407

# audio_code_offset = 64408
# soh = 64400
# eoh = 64401
# sot = 64402
# eot = 64403
# som = 64404
# eom = 64405
# sos = 64406
# eos = 64407


def tokenize_audio(
    audio: torch.Tensor,  # [B, C, T]
    starting_offset: int = AUDIO_CODE_TOKEN_OFFSET,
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


def process_sample(
    tokenizer,
    encoder: MimiModel,
    sample: dict,
    # device: str = "cpu",
    transcript_key: str = "transcript",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    codebooks: int = 8,
) -> dict:
    audio = sample["audio"]["array"]
    codebook_size = encoder.cardinality
    maximum_codes = codebooks * codebook_size
    ret = {}

    # assert encoder.num_codebooks == codebooks, f"Encoder has {encoder.num_codebooks} codebooks, expected {codebooks}."
    # assert sample["audio"]["sampling_rate"] == 24000, "Audio must be resampled to 24000 Hz."

    audio = torch.tensor(audio, dtype=torch.float32, device=device).unsqueeze(0)  # Add batch dimension
    audio = audio.unsqueeze(0)  # Add channel dimension

    # Tokenize the audio codes
    result = encoder.encode(audio)
    codes = tokenize_audio(result)

    # Assert at all codes are within the expected range
    # >= 151673 and < 151673 + (codebooks * 2048)
    assert all(AUDIO_CODE_TOKEN_OFFSET <= code < AUDIO_CODE_TOKEN_OFFSET + maximum_codes for code in codes), "Audio codes are out of the expected range."


    text_ids = tokenizer.encode(sample[transcript_key], add_special_tokens=False)
    input_ids = (
        [BOS_TOKEN, SOH, SOT] +
        text_ids +
        [EOT, EOH, SOM, SOS] +
        codes +
        [EOS, EOM]
    )

    ret["input_ids"] = input_ids
    ret["labels"] = input_ids  # For training, labels are the same as input
    ret["attention_mask"] = [1] * len(input_ids)  # All tokens
    return ret
