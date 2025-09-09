import os

import torch
os.environ["CUDA_VISIBLE_DEVICES"] = "1"


from datasets import Dataset, load_dataset, IterableDataset, Audio, Features, Value, Sequence
from dotenv import load_dotenv

from src.mimi import MimiModel  # Assuming you have a custom MimiModel class


load_dotenv()


def process_sample(
    encoder: MimiModel,
    sample: dict,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> dict:
    audio = sample["mp3"]["array"]
    text = sample['json']['text']
    duration = sample['json']['duration']
    dnsmos = sample['json']['dnsmos']

    ret = {}

    audio = torch.tensor(audio, dtype=torch.float32, device=device).unsqueeze(0)  # Add batch dimension
    audio = audio.unsqueeze(0)  # Add channel dimension

    # Tokenize the audio codes
    result = encoder.encode(audio) # [B, K, T]

    # flatten the result to [B, K * T]
    flattened = result.flatten(start_dim=1)

    # convert to list of integers
    codes = flattened[0].tolist()

    ret["codes"] = codes
    ret['length'] = len(codes)
    ret['text'] = text.strip()  # Ensure text is stripped of leading/trailing whitespace
    ret['duration'] = duration
    ret['dnsmos'] = dnsmos

    return ret


def main():
    encoder = MimiModel.from_pretrained(
        hf_repo="kyutai/tts-1.6b-en_fr",
        model_name="tokenizer-e351c8d8-checkpoint125.safetensors",
        device='cuda',
    )

    # Set the number of codebooks to 8
    encoder.set_num_codebooks(8)

    def _process_sample(sample):
        return process_sample(encoder, sample)


    features = Features({
        'codes': Sequence(Value('int64')),
        'length': Value('int64'),
        'text': Value('string'),
        'duration': Value('float64'),
        'dnsmos': Value('float64')
    })


    # path = "Emilia-YODAS/EN/*.tar" # Same for Emilia; just replace "Emilia-YODAS/" with "Emilia/"
    path = "Emilia/EN/*.tar"
    dataset: IterableDataset = load_dataset("amphion/Emilia-Dataset", data_files={"en": path}, split="en", streaming=True)
    dataset = dataset.take(10_000_000)  # Limit to 10 million samples

    # Cast the mp3 column to Audio
    dataset = dataset.cast_column("mp3", Audio(sampling_rate=24000))
    dataset = dataset.map(
        _process_sample,
        remove_columns=[name for name in dataset.column_names if name not in ['input_ids', 'length', 'text', 'duration', 'dnsmos']],
    )

    def sample_generator():
        for sample in dataset:
            yield sample

    # Create dataset from generator
    final_dataset = Dataset.from_generator(
        sample_generator,
        features=features
    )

    final_dataset.push_to_hub(
        repo_id="jspaulsen/emilia-en-mimi-large",
        private=False,
        token=os.getenv("HF_TOKEN"),
    )
    # dataset.push_to_hub(


if __name__ == "__main__":
    main()
